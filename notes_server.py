from pathlib import Path
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("LocalNotes")
NOTES_DIR = Path(__file__).parent / "notes"
NOTES_DIR.mkdir(exist_ok=True)


def _resolve_note(filename: str) -> Path:
    safe_name = Path(filename).name
    if not safe_name.endswith(".txt"):
        safe_name += ".txt"
    return NOTES_DIR / safe_name


@mcp.tool()
def list_notes() -> list[str]:
    """List all saved note filenames."""
    return sorted(p.name for p in NOTES_DIR.glob("*.txt"))


@mcp.tool()
def read_note(filename: str) -> str:
    """Read text content from a .txt file inside the local notes folder."""
    target = _resolve_note(filename)
    if not target.exists():
        return f"NOT_FOUND: {target.name}"
    return target.read_text(encoding="utf-8")


@mcp.tool()
def write_note(filename: str, content: str) -> str:
    """Save text content to a .txt file inside the local notes folder."""
    target = _resolve_note(filename)
    target.write_text(content, encoding="utf-8")
    return f"Saved {target.name}"


if __name__ == "__main__":
    mcp.run(transport="stdio")