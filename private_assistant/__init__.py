"""Private AI Assistant demo: retrieval-augmented chat over a visitor's own documents, in a per-session sandbox."""
from .core import SessionIndex, Redactor  # noqa: F401
from .packs import PACKS  # noqa: F401


def render(*args, **kwargs):
    """Render the demo page. Imported lazily so ``private_assistant.core`` stays Streamlit-free."""
    from .ui import render as _render

    return _render(*args, **kwargs)
