"""The LangGraph StateGraph: nodes, edges and the two routing decisions.

    START -> intake -> assess_request --(clear?)--> plan_search --(review?)--> [review_plan] -> search_agent
                            ^      |no                                                         |   ^
                            |      v                                              tool_calls?  v   | rounds left
                            +-- clarify (interrupt)                                         run_tools
                                                                                               | rounds used / no calls
    search_agent --no tool calls--> collect --(enough?)--> Send x N -> analyse_batch -> merge_analysis -> write_brief -> END
                                       |  too few & retries left                    (parallel)
                                       v
                                    broaden -> search_agent
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from . import nodes
from . import schemas
from .schemas import ScoutState

# Our Pydantic models are stored in checkpoints; allow-list them explicitly for safe deserialisation.
_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[
    ("scout.schemas", name) for name in dir(schemas)
    if isinstance(getattr(schemas, name), type) and issubclass(getattr(schemas, name), schemas.BaseModel)
])


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("assess_request", nodes.assess_request)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("search_agent", nodes.search_agent)
    g.add_node("run_tools", nodes.run_tools)
    g.add_node("collect", nodes.collect)
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("merge_analysis", nodes.merge_analysis)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: is the request clear? (else pause and ask, then re-assess with the answers)
    g.add_conditional_edges("assess_request", nodes.route_after_assess, ["clarify", "plan_search"])
    g.add_edge("clarify", "assess_request")
    g.add_conditional_edges("plan_search", nodes.route_after_plan, ["review_plan", "search_agent"])
    g.add_edge("review_plan", "search_agent")
    # Tool-calling loop: the model picks queries; we execute them and let it react once more
    g.add_conditional_edges("search_agent", nodes.route_after_agent, ["run_tools", "collect"])
    g.add_conditional_edges("run_tools", nodes.route_after_tools, ["search_agent", "collect"])
    # Decision 2: enough postings? (else broaden, max 2 times in total) -> fan out batches with Send.
    # Checked twice: cheaply after the title filter (before spending LLM calls), and again after the
    # LLM has judged relevance, because that is the real count the brief rests on.
    g.add_conditional_edges("collect", nodes.route_after_collect,
                            ["broaden", "analyse_batch", "merge_analysis", "write_brief"])
    g.add_edge("broaden", "search_agent")
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_conditional_edges("merge_analysis", nodes.route_after_merge, ["broaden", "write_brief"])
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(serde=_SERDE), store=store)
