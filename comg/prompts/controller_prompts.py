"""Unified Reasoning Controller Prompt Specification and Action Parser (Appendix I)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


SYSTEM_INSTRUCTION = (
    "You are an expert Knowledge Graph reasoning agent operating in an incomplete graph environment. "
    "Your goal is to answer the given question accurately by navigating explicit graph relations, "
    "applying verified multi-hop logical shortcuts, and retrieving external text passages only when "
    "internal graph evidence is insufficient."
)

TASK_REQUIREMENT_BLOCK = """Task Requirement: Inspect z_t and C_t, then select exactly one valid command from A(s_t):
1. TOPO[r_sel]: Expand one hop along a listed explicit relation r_sel to update E_topo (semantically opaque CVT relays are traversed and folded automatically).
2. LOGIC[psi_id]: Execute a listed Horn rule template psi in Psi (indexed by psi_id) to instantiate an intra-graph shortcut edge in E_logic.
3. SEM[q_gap]: Issue a focused gap query q_gap to retrieve Top-K passages from the external corpus D into E_sem when intra-graph paths fail.
4. BACKTRACK[v_prev]: Record the failed branch in E_dead,t for the current query and revert to a prior valid frontier node v_prev in V_vis,t.
5. FINISH[P_q]: Terminate the trajectory and emit the complete set of exact KG entity names P_q grounded in C_t (formatted as ans_1 | ans_2 | ...).
Prioritize explicit graph triples and verified logical shortcuts over external retrieval whenever internal evidence suffices. Never fabricate relations, rule IDs, or frontier nodes outside A(s_t), and ground all final answers strictly in C_t.

Output Format:
Thought: <Concise Step Analysis Over z_t and C_t>
Action: <Single Valid Command from A(s_t)>"""


@dataclass
class ParsedAction:
    """Structured command parsed from controller output."""

    action_type: str  # TOPO, LOGIC, SEM, BACKTRACK, FINISH
    arg: str
    thought: str = ""


def build_controller_prompt(
    question: str,
    summary_line: str,
    context_c_t: str,
    legal_actions: Any,
) -> str:
    """Serialize state s_t = <q, v_t, C_t, z_t> and hard-masked A(s_t) matching Appendix I."""
    topo_str = ", ".join(legal_actions.topo_relations) if legal_actions.topo_relations else "[None]"
    if legal_actions.masked_relations:
        masked_list = ", ".join(legal_actions.masked_relations[:5])
        topo_str += f" ({masked_list} hard-masked by E_dead,t)"

    if legal_actions.logic_rules:
        logic_lines = "\n    ".join(rule.format_template() for rule in legal_actions.logic_rules)
    else:
        logic_lines = "[None]"

    if legal_actions.backtrack_nodes:
        bt_str = ", ".join(f"{lbl}" for _, lbl in legal_actions.backtrack_nodes)
    else:
        bt_str = "[None]"

    sem_str = "SEM[<q_gap>]" if legal_actions.allow_sem else "[Disabled]"
    finish_str = "FINISH[<ans_1 | ans_2 | ...>]"

    return (
        f"Input Context:\n"
        f"- Goal Question (q): {question}\n"
        f"- Active Entity (v_t) & Structural Summary (z_t): {summary_line}\n"
        f"- Linearized Memory Context (C_t):\n{context_c_t}\n"
        f"- Legal Action Candidates (A(s_t)):\n"
        f"  TOPO: {topo_str}\n"
        f"  LOGIC:\n    {logic_lines}\n"
        f"  BACKTRACK: {bt_str}\n"
        f"  SEM: {sem_str}\n"
        f"  FINISH: {finish_str}\n\n"
        f"{TASK_REQUIREMENT_BLOCK}"
    )


_ACTION_REGEX = re.compile(
    r"(?:Action\s*:\s*)?\b(TOPO|LOGIC|SEM|BACKTRACK|FINISH)\s*\[([^\]]*)\]",
    re.IGNORECASE | re.DOTALL,
)
_THOUGHT_REGEX = re.compile(r"Thought\s*:\s*(.*?)(?=\n\s*Action\s*:|$)", re.IGNORECASE | re.DOTALL)


def parse_controller_output(raw_text: str) -> ParsedAction:
    """Parse `Thought: ...` and `Action: CMD[arg]` emitted by pi_theta."""
    thought = ""
    t_match = _THOUGHT_REGEX.search(raw_text)
    if t_match:
        thought = t_match.group(1).strip()

    matches = list(_ACTION_REGEX.finditer(raw_text))
    if matches:
        # Use the last explicit Action command if the model echoed syntax in Thought
        last = matches[-1]
        return ParsedAction(
            action_type=last.group(1).upper(),
            arg=last.group(2).strip(),
            thought=thought,
        )

    # Graceful fallback to FINISH with cleaned text if grammar was malformed
    cleaned = raw_text.strip().splitlines()[-1] if raw_text.strip() else ""
    return ParsedAction(action_type="FINISH", arg=cleaned, thought=thought)
