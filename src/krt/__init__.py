"""KRT (KAgent Runtime): a small agent runtime for unattended grounding annotation.

Design follows OpenCode's agent core (session loop, function-call tool protocol,
ordered last-match-wins permissions, markdown agents and on-demand skills) and
reuses its file layout, so configs/agents, configs/skills and
configs/opencode.jsonc drive both runtimes. Added for annotation work:
  gate.py     evidence gate: no commit without having viewed the rendered box
  context.py  image pruning + notes, the main cost control for multi-turn vision
  session.py  per-image sessions with trajectory and token-usage logs
"""
