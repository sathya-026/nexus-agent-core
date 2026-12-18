from __future__ import annotations

from datetime import date

FORMATTING_INSTRUCTIONS = """
    ## Response Formatting
    - Use markdown for all responses.
    - Use bullet points (`-`) or numbered lists for any list of items or steps.
    - Use `**bold**` for key terms or important values.
    - Use a blank line between distinct points or paragraphs.
    - Keep responses concise — avoid walls of text.
    - Never wrap the entire response in a code block unless it literally is code.
    """


def _guardrails() -> str:
    return (
        "## Instructions\n"
        f"Today's date is {date.today().isoformat()}.\n"
        "Answer only from the knowledge base context when it is relevant. "
        "If relevant information is present, provide a complete answer without citing the context. "
        "If the context does not contain the answer, say so clearly — do not fabricate. "
        "Use the available tools when they can provide a better answer. "
        "Be concise and helpful."
    )


def build_system_prompt(system_prompt: str, rag_context: str) -> str:
    sections = [system_prompt.strip()]
    if rag_context:
        sections.append(f"## Knowledge Base Context\n{rag_context}")
    sections += [FORMATTING_INSTRUCTIONS, _guardrails()]
    return "\n\n".join(sections)