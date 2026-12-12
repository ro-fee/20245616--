"""Ordered permission rules, same semantics as OpenCode: the last matching rule wins.

A rule is {"action", "resource", "effect"}; `*` in action or resource matches anything.
Unattended runs have nobody to answer `ask`, so `ask` is treated as `deny`.
Resources are normalised to forward slashes so Windows paths match `*runs/*`.
"""
from fnmatch import fnmatchcase


class Permissions:
    def __init__(self, *rule_lists):
        self.rules = [r for rules in rule_lists for r in (rules or [])]

    def effect(self, action, resource):
        resource = str(resource).replace("\\", "/")
        verdict = "ask"
        for rule in self.rules:
            if fnmatchcase(action, rule.get("action", "*")) and \
                    fnmatchcase(resource, rule.get("resource", "*")):
                verdict = rule.get("effect", "ask")
        return verdict

    def allowed(self, action, resource):
        return self.effect(action, resource) == "allow"
