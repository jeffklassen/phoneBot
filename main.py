import asyncio
import logging
import threading
import time
from typing import Optional

import typer
import uvicorn

from config.settings import settings
from core.call_manager import CallManager, call_registry
from core.task_parser import parse_task
from database import phone_directory
from database.db import get_db
from telephony import twilio_client
from cli.interface import (
    console, CallDisplay, print_call_result,
    print_phone_list, print_history,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("phonebot")

app = typer.Typer(help="PhoneBot — AI phone call assistant")


def _start_server_background():
    """Start FastAPI/Uvicorn in a background thread."""
    from api.server import app as fastapi_app
    config = uvicorn.Config(
        fastapi_app,
        host=settings.server_host,
        port=settings.server_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    # Wait until server is ready
    time.sleep(1.5)
    return server


@app.command()
def call(
    task: str = typer.Argument(..., help="Natural language task, e.g. 'Call Dr. Smith at 555-1234 and schedule a checkup'"),
):
    """Make a phone call to complete a task."""
    asyncio.run(_do_call(task))


async def _do_call(task: str):
    await get_db()  # Initialize DB

    console.print(f"[cyan]Parsing task...[/cyan]")
    parsed = parse_task(task)
    console.print(f"  Goal: {parsed.goal}")

    # Resolve phone number
    phone_number = parsed.phone_number
    if not phone_number and parsed.target_org:
        org, numbers = await phone_directory.lookup(parsed.target_org)
        if numbers:
            phone_number = numbers[0].number
            console.print(f"  Found {parsed.target_org} in directory: {phone_number}")

    if not phone_number:
        console.print("[red]No phone number found. Provide one in the task or add it to the directory.[/red]")
        raise typer.Exit(1)

    # Pre-load TTS/STT models before making the call
    if settings.tts_provider == "qwen3":
        console.print("[cyan]Loading TTS model...[/cyan]")
        from tts.qwen3_tts_client import _get_model as _get_tts_model
        await _get_tts_model()
    if settings.stt_provider == "qwen3":
        console.print("[cyan]Loading STT model...[/cyan]")
        from stt.qwen3_asr_client import _get_model as _get_stt_model
        await _get_stt_model()

    # Start server
    _start_server_background()

    twiml_url = f"{settings.public_base_url}/webhooks/voice"
    status_url = f"{settings.public_base_url}/webhooks/call-status"

    console.print(f"[cyan]Calling {phone_number}...[/cyan]")
    call_sid = twilio_client.initiate_call(phone_number, twiml_url, status_url)

    # Create DB call log
    org, numbers = await phone_directory.lookup(parsed.target_org or "")
    org_id = org.id if org else None
    phone_id = numbers[0].id if numbers else None
    call_log = await phone_directory.create_call_log(call_sid, task, org_id, phone_id)

    # Register call manager
    manager = CallManager(call_sid, parsed, call_log.id)
    call_registry[call_sid] = manager

    # Live display
    display = CallDisplay(task, phone_number)
    display.start()

    # Patch engine to update display
    original_process = manager.engine.process_utterance

    async def display_process(transcript):
        display.add_line(f"THEM: {transcript}")
        response = await original_process(transcript)
        if response.say:
            display.add_line(f"BOT:  {response.say}")
        return response

    manager.engine.process_utterance = display_process

    # Patch hold display
    original_pipeline_hold_start = None  # Will be set after pipeline attaches

    try:
        timeout = settings.max_call_duration_minutes * 60
        await manager.wait_until_done(timeout_s=float(timeout))
    except asyncio.TimeoutError:
        display.set_status("Timed out")
        twilio_client.hang_up(call_sid)
        await manager.finalize("timeout")
    finally:
        display.stop()

    print_call_result(manager.get_result())


@app.command()
def serve():
    """Start the webhook server only (no call)."""
    from api.server import app as fastapi_app
    console.print(f"[cyan]Starting server on {settings.server_host}:{settings.server_port}[/cyan]")
    uvicorn.run(fastapi_app, host=settings.server_host, port=settings.server_port, log_level="info")


@app.command()
def lookup(org_name: str = typer.Argument(..., help="Organization name to look up")):
    """Look up a phone number in the directory."""
    async def _run():
        await get_db()
        org, numbers = await phone_directory.lookup(org_name)
        if not org:
            console.print(f"[yellow]No entry found for '{org_name}'[/yellow]")
        else:
            console.print(f"[bold]{org.name}[/bold]  [dim]{org.category or ''}[/dim]")
            for n in numbers:
                console.print(f"  {n.number}  [dim]{n.label or ''}[/dim]")
    asyncio.run(_run())


@app.command("add-number")
def add_number(
    org_name: str = typer.Argument(..., help="Organization name"),
    number: str = typer.Argument(..., help="Phone number (e.g. +15551234567)"),
    label: str = typer.Option("main", help="Label: main, appointments, billing, etc."),
    category: Optional[str] = typer.Option(None, help="Category: medical, dental, business, etc."),
):
    """Add a phone number to the directory."""
    async def _run():
        await get_db()
        entry = await phone_directory.add_entry(org_name, number, label, category)
        console.print(f"[green]Saved:[/green] {org_name} → {entry.number} ({label})")
    asyncio.run(_run())


@app.command()
def directory():
    """List all entries in the phone directory."""
    async def _run():
        await get_db()
        entries = await phone_directory.list_all()
        print_phone_list(entries)
    asyncio.run(_run())


@app.command()
def history(last: int = typer.Option(10, help="Number of recent calls to show")):
    """Show recent call history."""
    async def _run():
        await get_db()
        records = await phone_directory.get_call_history(last)
        print_history(records)
    asyncio.run(_run())


if __name__ == "__main__":
    app()
