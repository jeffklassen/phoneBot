import asyncio
from datetime import datetime

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()


def format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


class CallDisplay:
    """Rich Live display for an active call."""

    def __init__(self, task: str, phone_number: str):
        self._task = task[:70] + "…" if len(task) > 70 else task
        self._phone = phone_number
        self._status = "Dialing..."
        self._lines: list[str] = []
        self._start = datetime.now()
        self._hold_s = 0.0
        self._live: Live | None = None

    def start(self):
        self._live = Live(self._render(), refresh_per_second=2, console=console)
        self._live.start()

    def stop(self):
        if self._live:
            self._live.stop()

    def set_status(self, status: str):
        self._status = status
        self._refresh()

    def add_line(self, line: str):
        self._lines.append(line)
        if len(self._lines) > 20:
            self._lines = self._lines[-20:]
        self._refresh()

    def add_hold(self, seconds: float):
        self._hold_s += seconds
        self._refresh()

    def _refresh(self):
        if self._live:
            self._live.update(self._render())

    def _render(self) -> Panel:
        elapsed = (datetime.now() - self._start).total_seconds()
        header = (
            f"[bold]Task:[/bold]   {self._task}\n"
            f"[bold]Number:[/bold] {self._phone}\n"
            f"[bold]Status:[/bold] [cyan]{self._status}[/cyan]   "
            f"[bold]Duration:[/bold] {format_duration(elapsed)}   "
            f"[bold]Hold:[/bold] {format_duration(self._hold_s)}"
        )
        transcript = "\n".join(
            f"[green]{l}[/green]" if l.startswith("BOT:") else f"[white]{l}[/white]"
            for l in self._lines
        ) or "[dim]Waiting for connection...[/dim]"
        body = header + "\n\n" + transcript
        return Panel(body, title="[bold magenta]PhoneBot[/bold magenta]", box=box.ROUNDED)


def print_call_result(result: dict):
    console.print()
    table = Table(title="Call Result", box=box.SIMPLE_HEAVY, show_header=False)
    table.add_column("Field", style="bold cyan", width=16)
    table.add_column("Value")
    table.add_row("Status", result.get("status", ""))
    table.add_row("Outcome", result.get("outcome", ""))
    table.add_row("Hold time", f"{result.get('hold_duration_s', 0)}s")
    if result.get("summary"):
        table.add_row("Summary", result.get("summary"))
    console.print(table)
    if result.get("transcript"):
        console.print(Panel(result["transcript"], title="Transcript", box=box.MINIMAL))


def print_phone_list(entries: list[tuple]):
    if not entries:
        console.print("[yellow]No entries in phone directory.[/yellow]")
        return
    table = Table(title="Phone Directory", box=box.SIMPLE_HEAVY)
    table.add_column("Organization", style="bold")
    table.add_column("Number")
    table.add_column("Label")
    table.add_column("Category")
    for org, numbers in entries:
        for n in numbers:
            table.add_row(org.name, n.number, n.label or "", org.category or "")
    console.print(table)


def print_history(records: list[dict]):
    if not records:
        console.print("[yellow]No call history.[/yellow]")
        return
    table = Table(title="Call History", box=box.SIMPLE_HEAVY)
    table.add_column("#", width=4)
    table.add_column("Org", style="bold")
    table.add_column("Task")
    table.add_column("Status")
    table.add_column("Outcome")
    table.add_column("When")
    for i, r in enumerate(records, 1):
        task_short = (r["task"][:40] + "…") if len(r["task"]) > 40 else r["task"]
        table.add_row(
            str(i),
            r.get("org_name") or "—",
            task_short,
            r.get("status") or "—",
            r.get("outcome") or "—",
            str(r.get("started_at") or "")[:16],
        )
    console.print(table)
