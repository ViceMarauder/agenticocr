
from typing import TypedDict, Optional, Dict, Any

class OCRState(TypedDict):
    """Shared state passed between LangGraph nodes."""
    raw_data: str                     # full JSON request as string
    parsed: Dict[str, Any]            # parsed dict
    file_path: str                    # uploaded file path
    preprocessed_image: Optional[str] # path to preprocessed image
    engine: Optional[str]             # "gpt" or "onnx" (selected by decision agent)
    result: Optional[Dict[str, Any]]  # full normalized result payload
