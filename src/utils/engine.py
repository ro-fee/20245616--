"""vLLM 引擎封装：显存自适应 + JSONL 断点缓存。

本模块处理两类工程问题：

显存
    gpu_memory_utilization 是显卡【总量】的比例，不是空闲量的比例。
    引擎初始化时会二次读取空闲显存，因此必须留出余量。
    判断显存是否够用要看滑动窗口最小值，瞬时读数会被邻居进程的波动骗过。

断点
    长时间推理可能被抢占，所有结果按批 flush + fsync 落盘，
    重启后自动跳过已完成条目。
"""
import json
import os
import subprocess
import time

GIB = 1024 ** 3


def free_gib():
    """通过 nvidia-smi 读取 0 号卡空闲显存（GiB）。"""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0]) / 1024.0


def total_gib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0]) / 1024.0


def wait_for_gpu(need_gib, samples=6, interval=10.0, timeout_s=None, log=print):
    """阻塞直到空闲显存的【滑动窗口最小值】超过 need_gib。

    用瞬时读数判断会出现「点检通过、随后 KV cache 不足而崩溃」的情况，
    滑动窗口可以滤掉邻居进程释放显存的瞬时毛刺。
    """
    start = time.time()
    window = []
    while True:
        window.append(free_gib())
        window = window[-samples:]
        if len(window) >= samples and min(window) >= need_gib:
            return min(window)
        if timeout_s is not None and (time.time() - start) > timeout_s:
            raise TimeoutError(
                f"waited {timeout_s}s, window min={min(window):.1f} < need={need_gib:.1f}"
            )
        log(f"[gpu] avail={window[-1]:.1f} min={min(window):.1f} need={need_gib:.1f}")
        time.sleep(interval)


def resolve_gpu_fraction(headroom_gib=2.0, use_frac_of_free=0.80):
    """把当前空闲显存换算成占【总显存】的比例。

    只取空闲量的 80% 且至少保留 headroom_gib，因为引擎会在数秒后
    再次读取空闲显存，期间可能被其他进程占用。
    """
    free = free_gib()
    total = total_gib()
    usable = max(0.0, min(free * use_frac_of_free, free - headroom_gib))
    frac = usable / total
    return max(0.05, min(0.92, frac))


def build_engine(model_path, max_model_len=8192, max_num_seqs=8,
                 max_num_batched_tokens=8192, limit_images=1,
                 gpu_fraction=None, enforce_eager=True, attempts=30,
                 wait_gib=None, log=print):
    """构造 vLLM 引擎，自动重试以应对启动时的显存竞争。"""
    from vllm import LLM

    last = None
    for i in range(1, attempts + 1):
        if wait_gib:
            wait_for_gpu(wait_gib, log=log)
        frac = gpu_fraction if gpu_fraction else resolve_gpu_fraction()
        log(f"[engine] attempt {i}/{attempts} gpu_memory_utilization={frac:.3f} "
            f"(free={free_gib():.1f}GiB)")
        try:
            return LLM(
                model=model_path,
                gpu_memory_utilization=frac,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                limit_mm_per_prompt={"image": limit_images},
                mm_processor_cache_gb=0,   # 旧参数名会被静默忽略，必须用这个
                enforce_eager=enforce_eager,
                trust_remote_code=True,
                dtype="float16",
            )
        except Exception as exc:  # noqa: BLE001 启动竞争的异常类型较宽
            last = exc
            log(f"[engine] failed: {type(exc).__name__}: {exc}")
            time.sleep(30)
    raise RuntimeError(f"engine failed after {attempts} attempts: {last}")


class JsonlCache:
    """追加式断点缓存，每批写入后 flush + fsync。"""

    def __init__(self, path, key="qid"):
        self.path = path
        self.key = key
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.done = {}
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue  # 进程被强杀时可能留下半行，跳过
                    if key in rec:
                        self.done[rec[key]] = rec
        self._fh = open(path, "a")

    def __contains__(self, k):
        return k in self.done

    def __len__(self):
        return len(self.done)

    def get(self, k, default=None):
        return self.done.get(k, default)

    def write(self, records):
        for rec in records:
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.done[rec[self.key]] = rec
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass
