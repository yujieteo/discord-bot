def said(content: object = None, view: object = None) -> str:
    text = getattr(view, "text", None)
    return str(content if text is None else text)
