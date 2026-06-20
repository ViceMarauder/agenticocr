from langgraph.graph import StateGraph, END
from agent_state import OCRState
from agent_tools import decision_agent, preprocessing_agent, gpt_ocr_agent, onnx_ocr_agent

def build_ocr_graph():
    workflow = StateGraph(OCRState)
    workflow.add_node("decision", decision_agent)
    workflow.add_node("preprocess", preprocessing_agent)
    workflow.add_node("gpt_ocr", gpt_ocr_agent)
    workflow.add_node("onnx_ocr", onnx_ocr_agent)

    workflow.set_entry_point("decision")
    workflow.add_edge("decision", "preprocess")

    workflow.add_conditional_edges(
        "preprocess",
        lambda state: state.get("engine", "onnx"),
        {"gpt": "gpt_ocr", "onnx": "onnx_ocr"}
    )

    workflow.add_edge("gpt_ocr", END)
    workflow.add_edge("onnx_ocr", END)

    return workflow.compile()

ocr_app = build_ocr_graph()