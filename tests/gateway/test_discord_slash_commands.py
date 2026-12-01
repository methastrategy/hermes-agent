"""Tests for native Discord slash command fast-paths (thread creation & auto-thread)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import sys

import pytest

from gateway.config import PlatformConfig


def _ensure_discord_mock():
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        # Real discord is installed — nothing to do.
        return

    if sys.modules.get("discord") is None:
        discord_mod = MagicMock()
        discord_mod.Intents.default.return_value = MagicMock()
        discord_mod.DMChannel = type("DMChannel", (), {})
        discord_mod.Thread = type("Thread", (), {})
        discord_mod.ForumChannel = type("ForumChannel", (), {})
        discord_mod.Interaction = object

        # Lightweight mock for app_commands.Group and Command used by
        # _register_skill_group.
        class _FakeGroup:
            def __init__(self, *, name, description, parent=None):
                self.name = name
                self.description = description
                self.parent = parent
                self._children: dict[str, object] = {}
                if parent is not None:
                    parent.add_command(self)

            def add_command(self, cmd):
                self._children[cmd.name] = cmd

        class _FakeCommand:
            def __init__(self, *, name, description, callback, parent=None):
                self.name = name
                self.description = description
                self.callback = callback
                self.parent = parent

        discord_mod.app_commands = SimpleNamespace(
            describe=lambda **kwargs: (lambda fn: fn),
            choices=lambda **kwargs: (lambda fn: fn),
            autocomplete=lambda **kwargs: (lambda fn: fn),
            Choice=lambda **kwargs: SimpleNamespace(**kwargs),
            Group=_FakeGroup,
            Command=_FakeCommand,
        )

        ext_mod = MagicMock()
        commands_mod = MagicMock()
        commands_mod.Bot = MagicMock
        ext_mod.commands = commands_mod

        sys.modules["discord"] = discord_mod
        sys.modules.setdefault("discord.ext", ext_mod)
        sys.modules.setdefault("discord.ext.commands", commands_mod)

    # Whether we just installed the mock OR another test module installed
    # it first via its own _ensure_discord_mock, force the decorators we
    # need onto discord.app_commands — the flat /skill command uses
    # @app_commands.autocomplete and not every other mock stub exposes it.
    _app = getattr(sys.modules["discord"], "app_commands", None)
    if _app is not None and not hasattr(_app, "autocomplete"):
        try:
            _app.autocomplete = lambda **kwargs: (lambda fn: fn)
        except Exception:
            pass


_ensure_discord_mock()

from plugins.platforms.discord.adapter import DiscordAdapter


class FakeTree:
    def __init__(self):
        self.commands = {}

    def command(self, *, name, description):
        def decorator(fn):
            self.commands[name] = fn
            return fn

        return decorator

    def add_command(self, cmd):
        self.commands[cmd.name] = cmd

    def get_commands(self):
        return [SimpleNamespace(name=n) for n in self.commands]


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.delenv("DISCORD_ALLOWED_CHANNELS", raising=False)
    monkeypatch.delenv("DISCORD_IGNORED_CHANNELS", raising=False)
    monkeypatch.delenv("DISCORD_FREE_RESPONSE_CHANNELS", raising=False)
    monkeypatch.delenv("DISCORD_NO_THREAD_CHANNELS", raising=False)
    monkeypatch.delenv("DISCORD_SMART_THREAD_TITLES", raising=False)
    config = PlatformConfig(enabled=True, token="***")
    adapter = DiscordAdapter(config)
    adapter._client = SimpleNamespace(
        tree=FakeTree(),
        get_channel=lambda _id: None,
        fetch_channel=AsyncMock(),
        user=SimpleNamespace(id=99999, name="HermesBot"),
    )
    adapter._text_batch_delay_seconds = 0  # disable batching for tests
    # Slash auth is exercised in test_discord_slash_auth.py — bypass it here
    # so registration / dispatch / thread behavior tests don't have to
    # construct a full auth context (allowlist / channel scope).
    adapter._check_slash_authorization = AsyncMock(return_value=True)
    return adapter


def test_patchable_payload_excludes_install_and_context_metadata(adapter):
    payload = {
        "type": 1,
        "name": "status",
        "description": "Show Hermes session status",
        "options": [],
        "contexts": [2, 0, 1],
        "integration_types": [1, 0],
    }

    assert adapter._patchable_app_command_payload(payload) == {
        "name": "status",
        "description": "Show Hermes session status",
        "options": [],
    }


# ------------------------------------------------------------------
# /thread slash command registration
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_registers_native_thread_slash_command(adapter):
    # The /thread slash closure now delegates ALL the work — including
    # defer() — to _handle_thread_create_slash so the auth gate can send
    # an ephemeral rejection on the still-unresponded interaction. The
    # closure should just forward.
    adapter._handle_thread_create_slash = AsyncMock()
    adapter._register_slash_commands()

    command = adapter._client.tree.commands["thread"]
    interaction = SimpleNamespace(
        response=SimpleNamespace(defer=AsyncMock()),
    )

    await command(interaction, name="Planning", message="", auto_archive_duration=1440)

    # defer is now performed inside _handle_thread_create_slash, AFTER the
    # auth check passes — not by the closure.
    interaction.response.defer.assert_not_awaited()
    adapter._handle_thread_create_slash.assert_awaited_once_with(interaction, "Planning", "", 1440)


@pytest.mark.asyncio
async def test_run_simple_slash_executes_when_defer_interaction_expired(adapter):
    class UnknownInteraction(Exception):
        status = 404
        code = 10062

    interaction = SimpleNamespace(
        channel=_FakeTextChannel(channel_id=123, name="general"),
        channel_id=123,
        guild_id=456,
        user=SimpleNamespace(id=42, name="Jezza", display_name="Jezza"),
        response=SimpleNamespace(defer=AsyncMock(side_effect=UnknownInteraction("Unknown interaction"))),
        edit_original_response=AsyncMock(),
        delete_original_response=AsyncMock(),
    )
    adapter.handle_message = AsyncMock()

    await adapter._run_simple_slash(interaction, "/reset", "Session reset~")

    interaction.response.defer.assert_awaited_once_with(ephemeral=True)
    adapter.handle_message.assert_awaited_once()
    event = adapter.handle_message.await_args.args[0]
    assert event.text == "/reset"
    assert event.source.chat_id == "123"
    interaction.edit_original_response.assert_not_awaited()
    interaction.delete_original_response.assert_not_awaited()


# ------------------------------------------------------------------
# Auto-registration from COMMAND_REGISTRY
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_registers_plugin_commands_for_discord(adapter):
    """Plugin slash commands should appear as native Discord app commands."""
    adapter._run_simple_slash = AsyncMock()

    with patch(
        "hermes_cli.plugins.get_plugin_commands",
        return_value={
            "metricas": {
                "handler": lambda _a: "ok",
                "description": "Metrics dashboard",
                "args_hint": "dias:7 formato:json",
                "plugin": "metrics-plugin",
            }
        },
    ):
        adapter._register_slash_commands()

    tree_names = set(adapter._client.tree.commands.keys())
    assert "metricas" in tree_names

    metricas_cmd = adapter._client.tree.commands["metricas"]
    interaction = SimpleNamespace()
    await metricas_cmd.callback(interaction, args="dias:7 formato:json")
    adapter._run_simple_slash.assert_awaited_once_with(
        interaction, "/metricas dias:7 formato:json"
    )


@pytest.mark.asyncio
async def test_plugin_command_name_conflict_skipped(adapter):
    """A plugin command that collides with a built-in must not override it."""
    adapter._run_simple_slash = AsyncMock()

    with patch(
        "hermes_cli.plugins.get_plugin_commands",
        return_value={
            "status": {
                "handler": lambda _a: "plugin-status",
                "description": "Plugin status",
                "args_hint": "",
                "plugin": "shadow-plugin",
            }
        },
    ):
        adapter._register_slash_commands()

    # Built-ins are registered via @tree.command as plain functions. A
    # plugin-registered override would install a _FakeCommand instance
    # (has .callback) via tree.add_command. If the conflict-skip logic
    # fires, the slot remains a bare function.
    status_entry = adapter._client.tree.commands["status"]
    assert callable(status_entry) and not hasattr(status_entry, "callback"), (
        "plugin registration overrode the built-in /status command — "
        "the already_registered skip must prevent this"
    )


# ------------------------------------------------------------------
# 100-command cap (Discord error 30032 guard)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_slash_command_registration_stays_under_discord_limit(adapter):
    """Registering far more commands than Discord allows must NOT push the
    tree over the 100-command hard cap.

    Discord rejects the ENTIRE command sync with error 30032 once the
    desired set exceeds 100 global application commands, silently breaking
    every slash command. The adapter must bound the desired set instead.
    Regression guard for samuraiheart's recurring
    "Maximum number of application commands reached (100)" sync failures.
    """
    from plugins.platforms.discord.adapter import _DISCORD_MAX_APP_COMMANDS

    adapter._run_simple_slash = AsyncMock()

    # 200 plugin commands — way past Discord's limit on their own.
    many_plugins = {
        f"plug{i:03d}": {
            "handler": lambda _a: "ok",
            "description": f"Plugin command {i}",
            "args_hint": "",
            "plugin": "stress-plugin",
        }
        for i in range(200)
    }

    with patch("hermes_cli.plugins.get_plugin_commands", return_value=many_plugins):
        adapter._register_slash_commands()

    tree_names = set(adapter._client.tree.commands.keys())

    # Contract: never exceed Discord's hard cap.
    assert len(tree_names) <= _DISCORD_MAX_APP_COMMANDS, (
        f"registered {len(tree_names)} commands — exceeds Discord's "
        f"{_DISCORD_MAX_APP_COMMANDS} limit and would fail sync with 30032"
    )

    # Native, high-priority commands are registered first and must survive
    # the cap — they are the core UX, not droppable overflow.
    for native in ("status", "stop", "new", "model", "help"):
        assert native in tree_names, f"/{native} (native) was dropped by the cap"

    # The cap must actually have dropped overflow — not every plugin fit.
    registered_plugins = [n for n in tree_names if n.startswith("plug")]
    assert len(registered_plugins) < 200, "cap did not drop any overflow commands"


# ------------------------------------------------------------------
# _handle_thread_create_slash — success, session dispatch, failure
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handle_thread_create_slash_reports_success(adapter):
    created_thread = SimpleNamespace(id=555, name="Planning", send=AsyncMock())
    parent_channel = SimpleNamespace(create_thread=AsyncMock(return_value=created_thread), send=AsyncMock())
    interaction_channel = SimpleNamespace(parent=parent_channel)
    interaction = SimpleNamespace(
        channel=interaction_channel,
        channel_id=123,
        user=SimpleNamespace(display_name="Jezza", id=42),
        guild=SimpleNamespace(name="TestGuild"),
        followup=SimpleNamespace(send=AsyncMock()),
        response=SimpleNamespace(defer=AsyncMock()),
    )

    await adapter._handle_thread_create_slash(interaction, "Planning", "Kickoff", 1440)

    parent_channel.create_thread.assert_awaited_once_with(
        name="Planning",
        auto_archive_duration=1440,
        reason="Requested by Jezza via /thread",
    )
    created_thread.send.assert_awaited_once_with("Kickoff")
    # Thread link shown to user
    interaction.followup.send.assert_awaited()
    args, kwargs = interaction.followup.send.await_args
    assert "<#555>" in args[0]
    assert kwargs["ephemeral"] is True


@pytest.mark.asyncio
async def test_handle_thread_create_slash_falls_back_to_seed_message(adapter):
    created_thread = SimpleNamespace(id=555, name="Planning")
    seed_message = SimpleNamespace(id=777, create_thread=AsyncMock(return_value=created_thread))
    channel = SimpleNamespace(
        create_thread=AsyncMock(side_effect=RuntimeError("direct failed")),
        send=AsyncMock(return_value=seed_message),
    )
    interaction = SimpleNamespace(
        channel=channel,
        channel_id=123,
        user=SimpleNamespace(display_name="Jezza", id=42),
        guild=SimpleNamespace(name="TestGuild"),
        followup=SimpleNamespace(send=AsyncMock()),
        response=SimpleNamespace(defer=AsyncMock()),
    )

    await adapter._handle_thread_create_slash(interaction, "Planning", "Kickoff", 1440)

    channel.send.assert_awaited_once_with("Kickoff")
    seed_message.create_thread.assert_awaited_once_with(
        name="Planning",
        auto_archive_duration=1440,
        reason="Requested by Jezza via /thread",
    )
    interaction.followup.send.assert_awaited()


# ------------------------------------------------------------------
# _dispatch_thread_session — builds correct event and routes it
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_thread_session_builds_thread_event(adapter):
    """Dispatched event should have chat_type=thread and chat_id=thread_id."""
    interaction = SimpleNamespace(
        user=SimpleNamespace(display_name="Jezza", id=42),
        guild=SimpleNamespace(name="TestGuild"),
    )

    captured_events = []

    async def capture_handle(event):
        captured_events.append(event)

    adapter.handle_message = capture_handle

    thread = SimpleNamespace(id=555, name="Planning", guild=interaction.guild, topic=None,
                             parent=SimpleNamespace(id=100, name="general", guild=interaction.guild))
    await adapter._dispatch_thread_session(interaction, thread, "Hello!")

    assert len(captured_events) == 1
    event = captured_events[0]
    assert event.text == "Hello!"
    assert event.source.chat_id == "555"
    assert event.source.chat_type == "thread"
    assert event.source.thread_id == "555"
    assert "TestGuild" in event.source.chat_name


# ------------------------------------------------------------------
# _build_slash_event — preserve thread context for native slash commands
# ------------------------------------------------------------------


def test_build_slash_event_preserves_thread_context(adapter):
    interaction = SimpleNamespace(
        channel=_FakeThreadChannel(channel_id=555, name="Planning"),
        channel_id=555,
        user=SimpleNamespace(display_name="Jezza", id=42),
    )

    event = adapter._build_slash_event(interaction, "/status")

    assert event.text == "/status"
    assert event.source.chat_id == "555"
    assert event.source.chat_type == "thread"
    assert event.source.thread_id == "555"
    assert "TestGuild" in event.source.chat_name


# ------------------------------------------------------------------
# Auto-thread: _auto_create_thread
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_create_thread_strips_mention_syntax_from_name(adapter):
    """Thread names must not contain raw <@id>, <@&id>, or <#id> markers.

    Regression guard for #6336 — previously a message like
    ``<@&1490963422786093149> help`` would spawn a thread literally
    named ``<@&1490963422786093149> help``.
    """
    thread = SimpleNamespace(id=999, name="help")
    message = SimpleNamespace(
        content="<@&1490963422786093149> <@555> please help <#123>",
        create_thread=AsyncMock(return_value=thread),
        channel=SimpleNamespace(send=AsyncMock()),
        author=SimpleNamespace(display_name="Jezza"),
    )

    await adapter._auto_create_thread(message)

    name = message.create_thread.await_args[1]["name"]
    assert "<@" not in name, f"role/user mention leaked: {name!r}"
    assert "<#" not in name, f"channel mention leaked: {name!r}"
    assert name == "please help"


@pytest.mark.asyncio
async def test_rename_thread_edits_only_when_current_name_matches(adapter):
    thread = SimpleNamespace(
        id=999,
        name="raw user prompt",
        edit=AsyncMock(),
    )
    adapter._client.get_channel = lambda _id: thread

    result = await adapter.rename_thread(
        "999",
        "Semantic Session Title",
        only_if_current_name="raw user prompt",
    )

    assert result is True
    thread.edit.assert_awaited_once_with(
        name="Semantic Session Title",
        reason="Hermes semantic session title",
    )


# ------------------------------------------------------------------
# Auto-thread integration in _handle_message
# ------------------------------------------------------------------


import discord as _discord_mod


class _FakeTextChannel:
    """A channel that is NOT a discord.Thread or discord.DMChannel."""

    def __init__(self, channel_id=100, name="general", guild_name="TestGuild"):
        self.id = channel_id
        self.name = name
        self.guild = SimpleNamespace(name=guild_name, id=1)
        self.topic = None

    def history(self, *args, **kwargs):
        async def _empty():
            return
            yield  # pragma: no cover — make this an async generator

        return _empty()


class _FakeThreadChannel(_discord_mod.Thread):
    """isinstance(ch, discord.Thread) → True."""

    def __init__(self, channel_id=200, name="existing-thread", guild_name="TestGuild", parent_id=100):
        # Don't call super().__init__ — mock Thread is just an empty type
        self.id = channel_id
        self.name = name
        self.guild = SimpleNamespace(name=guild_name, id=1)
        self.topic = None
        self.parent = SimpleNamespace(id=parent_id, name="general", guild=SimpleNamespace(name=guild_name, id=1))

    def history(self, *args, **kwargs):
        async def _empty():
            return
            yield  # pragma: no cover — make this an async generator

        return _empty()


def _fake_message(channel, *, content="Hello", author_id=42, display_name="Jezza"):
    return SimpleNamespace(
        author=SimpleNamespace(id=author_id, display_name=display_name, bot=False),
        content=content,
        channel=channel,
        attachments=[],
        mentions=[],
        reference=None,
        created_at=None,
        id=12345,
    )


# ------------------------------------------------------------------
# Config bridge
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# /skill command registration (flat + autocomplete)
# ------------------------------------------------------------------


def test_register_skill_command_callback_dispatches_by_name(adapter):
    """The /skill callback should look up the skill by ``name`` and
    dispatch via ``_run_simple_slash`` with the real command key.
    """
    mock_categories = {
        "media": [
            ("gif-search", "Search for GIFs", "/gif-search"),
        ],
    }
    mock_uncategorized = [
        ("dogfood", "QA testing", "/dogfood"),
    ]

    with patch(
        "hermes_cli.commands_platforms.discord_skill_commands_by_category",
        return_value=(mock_categories, mock_uncategorized, 0),
    ):
        adapter._register_slash_commands()

    skill_cmd = adapter._client.tree.commands["skill"]
    assert skill_cmd.callback is not None

    # Stub out _run_simple_slash so we can verify the dispatched text.
    dispatched: list[str] = []

    async def fake_run(_interaction, text):
        dispatched.append(text)

    adapter._run_simple_slash = fake_run

    import asyncio

    fake_interaction = SimpleNamespace()
    # gif-search → /gif-search with no args
    asyncio.run(skill_cmd.callback(fake_interaction, name="gif-search"))
    # dogfood with args
    asyncio.run(skill_cmd.callback(fake_interaction, name="dogfood", args="my test"))

    assert dispatched == ["/gif-search", "/dogfood my test"]


def test_register_skill_command_payload_fits_discord_8kb_limit(adapter):
    """The /skill command registration payload must stay under Discord's
    ~8000-byte per-command limit even with a large skill catalog.

    This is the regression guard for #11321 / #10259. Simulates 500 skills
    (20 categories × 25 — the hard cap per category in the collector) and
    confirms the serialized command still fits. Autocomplete options are
    not part of this payload, so the budget is essentially constant.
    """
    import json

    # Simulate the largest catalog the collector will ever produce:
    # 20 categories × 25 skills each, with verbose 100-char descriptions.
    large_categories: dict[str, list[tuple[str, str, str]]] = {}
    long_desc = "A verbose description padded to approximately 100 chars " + "." * 42
    for i in range(20):
        cat = f"cat{i:02d}"
        large_categories[cat] = [
            (f"skill-{i:02d}-{j:02d}", long_desc, f"/skill-{i:02d}-{j:02d}")
            for j in range(25)
        ]

    with patch(
        "hermes_cli.commands_platforms.discord_skill_commands_by_category",
        return_value=(large_categories, [], 0),
    ):
        adapter._register_slash_commands()

    skill_cmd = adapter._client.tree.commands["skill"]
    # Approximate the serialized registration payload (name + description only).
    # Autocomplete options are NOT registered — they're fetched dynamically.
    payload = json.dumps({
        "name": skill_cmd.name,
        "description": skill_cmd.description,
        "options": [
            {"name": "name", "description": "Which skill to run", "type": 3, "required": True},
            {"name": "args", "description": "Optional arguments for the skill", "type": 3, "required": False},
        ],
    })
    assert len(payload) < 500, (
        f"Flat /skill command payload is ~{len(payload)} bytes — the whole "
        f"point of this design is that it stays small regardless of skill count"
    )




# ------------------------------------------------------------------
# _build_slash_event — guild/parent ids reach profile_routes (#69178, #91633)
# ------------------------------------------------------------------


def test_build_slash_event_routes_guild_profile_like_messages(adapter, monkeypatch):
    """A guild-keyed profile route must match a native slash command exactly
    as it matches a regular message: build_source needs guild_id (and the
    thread's parent_chat_id) or the route never fires and /new resets the
    default profile's session instead of the routed one."""
    from gateway import run as gateway_run
    from gateway.config import GatewayConfig
    from gateway.profile_routing import ProfileRoute

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(
        multiplex_profiles=True,
        profile_routes=[ProfileRoute(name="work", profile="work", platform="discord", guild_id="1")],
    )
    monkeypatch.setattr(gateway_run, "_multiplex_profile_homes", lambda _cfg: [("work", None)])
    adapter.gateway_runner = runner
    user = SimpleNamespace(display_name="Jezza", id=42)

    channel_event = adapter._build_slash_event(
        SimpleNamespace(channel=SimpleNamespace(id=200, name="general", guild=SimpleNamespace(id=1, name="G"), topic=None),
                        channel_id=200, guild_id=1, user=user),
        "/new",
    )
    thread_event = adapter._build_slash_event(
        SimpleNamespace(channel=_FakeThreadChannel(channel_id=555), channel_id=555, guild_id=None, user=user),
        "/status",
    )

    assert channel_event.source.guild_id == "1"
    assert channel_event.source.profile == "work"
    assert thread_event.source.guild_id == "1"
    assert thread_event.source.parent_chat_id == "100"
    assert thread_event.source.profile == "work"


# ------------------------------------------------------------------
# /discord-commands — adapter-native inventory of the native command tree
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_registers_native_discord_commands_slash(adapter):
    """``/discord-commands`` must land on the tree as its own native command."""
    adapter._register_slash_commands()

    assert "discord-commands" in adapter._client.tree.commands


@pytest.mark.asyncio
async def test_discord_commands_closure_delegates_to_adapter_handler(adapter):
    """The closure only forwards; the handler owns the auth gate and the response."""
    adapter._handle_discord_commands_slash = AsyncMock()
    adapter._register_slash_commands()

    command = adapter._client.tree.commands["discord-commands"]
    interaction = SimpleNamespace(response=SimpleNamespace(send_message=AsyncMock()))

    await command(interaction)

    adapter._handle_discord_commands_slash.assert_awaited_once_with(interaction)


@pytest.mark.asyncio
async def test_discord_commands_handler_reports_inventory_ephemerally(adapter):
    """The reply lists the registered commands and the sync state, as an ephemeral message."""
    adapter._client.tree.commands["help"] = SimpleNamespace(name="help", description="Show commands")
    adapter._client.tree.commands["status"] = SimpleNamespace(name="status", description="Session info")
    send_message = AsyncMock()
    interaction = SimpleNamespace(response=SimpleNamespace(send_message=send_message))

    await adapter._handle_discord_commands_slash(interaction)

    send_message.assert_awaited_once()
    kwargs = send_message.await_args.kwargs
    assert kwargs["ephemeral"] is True
    content = send_message.await_args.args[0]
    assert "/help" in content
    assert "/status" in content
    assert "safe" in content  # default sync policy


@pytest.mark.asyncio
async def test_discord_commands_handler_rejects_unauthorized(adapter):
    """An unauthorized user gets no inventory and no response body."""
    adapter._check_slash_authorization = AsyncMock(return_value=False)
    send_message = AsyncMock()
    interaction = SimpleNamespace(response=SimpleNamespace(send_message=send_message))

    await adapter._handle_discord_commands_slash(interaction)

    send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_discord_commands_handler_never_reaches_the_agent(adapter):
    """Adapter-native: the command must not dispatch a message to the LLM."""
    adapter.handle_message = AsyncMock()
    adapter._client.tree.commands["help"] = SimpleNamespace(name="help", description="Show commands")
    interaction = SimpleNamespace(response=SimpleNamespace(send_message=AsyncMock()))

    await adapter._handle_discord_commands_slash(interaction)

    adapter.handle_message.assert_not_awaited()


# ------------------------------------------------------------------
# DISCORD_AUTO_REGISTER_COMMANDS toggle
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_register_disabled_keeps_only_curated_native_set(adapter):
    """With the toggle off, COMMAND_REGISTRY commands must not join the tree."""
    adapter._auto_register_commands_enabled = lambda: False
    adapter._run_simple_slash = AsyncMock()

    adapter._register_slash_commands()

    names = set(adapter._client.tree.commands)
    # Curated native commands are present.
    assert "thread" in names
    assert "discord-commands" in names
    # Registry-driven commands are not.
    assert "goal" not in names
    assert "subgoal" not in names


@pytest.mark.asyncio
async def test_auto_register_enabled_keeps_registry_commands(adapter):
    """The default (toggle on) still exposes COMMAND_REGISTRY commands natively."""
    assert adapter._auto_register_commands_enabled() is True
    adapter._run_simple_slash = AsyncMock()

    adapter._register_slash_commands()

    names = set(adapter._client.tree.commands)
    assert "thread" in names
    assert "discord-commands" in names
    assert "goal" in names


# ------------------------------------------------------------------
# config.yaml -> env bridge for the slash-command surface knobs
# ------------------------------------------------------------------


def test_yaml_config_bridges_slash_command_knobs(monkeypatch):
    """``discord:`` YAML keys become the DISCORD_* env vars the adapter reads."""
    import os

    from plugins.platforms.discord.adapter import _apply_yaml_config

    for var in ("DISCORD_COMMAND_SYNC_POLICY", "DISCORD_AUTO_REGISTER_COMMANDS",
                "DISCORD_HIDE_SLASH_COMMANDS"):
        monkeypatch.delenv(var, raising=False)

    extra = _apply_yaml_config({}, {
        "command_sync_policy": "bulk",
        "auto_register_commands": False,
        "hide_slash_commands": True,
    })

    assert os.environ["DISCORD_COMMAND_SYNC_POLICY"] == "bulk"
    # Booleans must land as the lowercase strings the adapter compares against.
    assert os.environ["DISCORD_AUTO_REGISTER_COMMANDS"] == "false"
    assert os.environ["DISCORD_HIDE_SLASH_COMMANDS"] == "true"
    assert extra["command_sync_policy"] == "bulk"
    assert extra["auto_register_commands"] is False


# ------------------------------------------------------------------
# discord.guild_id — guild-scoped (instant) command sync
# ------------------------------------------------------------------


def test_guild_id_selects_guild_scoped_sync(adapter):
    """``discord.guild_id`` selects guild-scoped sync; empty = global."""
    assert adapter._get_discord_sync_guild_id() is None
    adapter.config.extra["guild_id"] = "1513267564422365264"
    assert adapter._get_discord_sync_guild_id() == "1513267564422365264"


def test_guild_id_rejects_non_snowflake(adapter):
    """A non-numeric guild id falls back to the global sync instead of crashing."""
    adapter.config.extra["guild_id"] = "not-a-snowflake"
    assert adapter._get_discord_sync_guild_id() is None


def test_sync_state_key_separates_global_and_guild(adapter):
    """A guild sync must not share the global sync's state slot (nor its fingerprint)."""
    global_key = adapter._command_sync_state_key("app123")
    adapter.config.extra["guild_id"] = "1513267564422365264"
    guild_key = adapter._command_sync_state_key("app123")
    assert global_key != guild_key
    assert "guild" in guild_key


def test_guild_id_bridges_from_yaml(monkeypatch):
    """``discord.guild_id`` reaches the adapter's extra block (an ID, not a flag)."""
    from plugins.platforms.discord.adapter import _apply_yaml_config

    extra = _apply_yaml_config({}, {"guild_id": "1513267564422365264"})
    assert extra["guild_id"] == "1513267564422365264"


def _sync_adapter(guild_id, existing_commands):
    """An adapter whose tree and HTTP layer are mocked for a sync diff."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    adapter = DiscordAdapter(PlatformConfig(
        enabled=True, token="***", extra={"guild_id": guild_id} if guild_id else {},
    ))
    http = MagicMock()
    for name in ("upsert_guild_command", "delete_guild_command", "edit_guild_command",
                 "upsert_global_command", "delete_global_command", "edit_global_command"):
        setattr(http, name, AsyncMock())
    tree = MagicMock()
    tree.get_commands.return_value = [
        SimpleNamespace(to_dict=lambda t: {"type": 1, "name": "help", "description": "NEW"}),
    ]
    tree.fetch_commands = AsyncMock(return_value=existing_commands)
    adapter._client = SimpleNamespace(tree=tree, http=http, application_id="app123")
    return adapter, http, tree


@pytest.mark.asyncio
async def test_guild_scoped_sync_uses_guild_endpoints():
    """With a guild configured, the sync hits the GUILD endpoints, never the global ones."""
    from types import SimpleNamespace

    existing = [SimpleNamespace(id=42, name="help", type=1,
                                to_dict=lambda: {"type": 1, "name": "help", "description": "OLD"})]
    adapter, http, tree = _sync_adapter("1513267564422365264", existing)

    summary = await adapter._safe_sync_slash_commands()

    assert summary["updated"] == 1
    http.edit_guild_command.assert_awaited_once()
    http.edit_global_command.assert_not_awaited()
    http.upsert_global_command.assert_not_awaited()
    # The guild id reaches both the fetch and the mutation.
    assert tree.fetch_commands.await_args.kwargs["guild"].id == 1513267564422365264
    assert str(http.edit_guild_command.await_args.args[1]) == "1513267564422365264"


@pytest.mark.asyncio
async def test_global_sync_still_uses_global_endpoints():
    """Without a guild configured, the sync is unchanged: global endpoints, no guild kwarg."""
    from types import SimpleNamespace

    existing = [SimpleNamespace(id=42, name="help", type=1,
                                to_dict=lambda: {"type": 1, "name": "help", "description": "OLD"})]
    adapter, http, tree = _sync_adapter(None, existing)

    summary = await adapter._safe_sync_slash_commands()

    assert summary["updated"] == 1
    http.edit_global_command.assert_awaited_once()
    http.edit_guild_command.assert_not_awaited()
    assert tree.fetch_commands.await_args.kwargs.get("guild") is None


@pytest.mark.asyncio
async def test_guild_scoped_sync_creates_with_upsert_guild_command():
    """A command that does not exist yet is created through the guild endpoint."""
    adapter, http, _tree = _sync_adapter("1513267564422365264", [])

    summary = await adapter._safe_sync_slash_commands()

    assert summary["created"] == 1
    http.upsert_guild_command.assert_awaited_once()
    http.upsert_global_command.assert_not_awaited()
    assert str(http.upsert_guild_command.await_args.args[1]) == "1513267564422365264"


# ------------------------------------------------------------------
# /agy — Antigravity skills with autocomplete
# ------------------------------------------------------------------


def _seed_agy(adapter, entries=None):
    """Seed the /agy catalog without touching disk.

    ``_register_agy_slash`` clears the catalog before scanning, so a stubbed
    scan has to REPOPULATE it — a no-op stub would leave the catalog empty and
    the command unregistered.
    """
    entries = list(entries or [("architect", "design systems", "antigravity_skills/architect")])

    def _fake_refresh():
        adapter._agy_entries = list(entries)
        adapter._agy_lookup = {n: (d, i) for n, d, i in entries}

    adapter._refresh_agy_catalog_state = _fake_refresh
    _fake_refresh()
    return entries


@pytest.mark.asyncio
async def test_registers_agy_slash_command(adapter):
    """``/agy`` lands on the tree as its own native command."""
    _seed_agy(adapter)

    adapter._register_agy_slash(adapter._client.tree)

    assert "agy" in adapter._client.tree.commands


@pytest.mark.asyncio
async def test_agy_catalog_scans_the_bundle(adapter, tmp_path, monkeypatch):
    """The catalog is scanned from disk, so slug-colliding skills are still offered."""
    from tools import skills_tool

    # A temp bundle: the test sandbox isolates HERMES_HOME, so the real skills
    # dir is not readable from a test.
    bundle = tmp_path / "antigravity_skills"
    for name in ("architect", "debug", "review", "medesign"):
        skill_dir = bundle / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: The {name} skill\n---\n\nBody.\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", tmp_path)

    adapter._refresh_agy_catalog_state()

    names = {n for n, _d, _i in adapter._agy_entries}
    # Every bundle skill is offered, including the ones whose slug collides with
    # a core Hermes command (/debug, /review) — /agy runs the SKILL, not the
    # core command.
    assert names == {"architect", "debug", "review", "medesign"}
    # Every entry carries a path-qualified identifier so the loader can reach it.
    for _n, _d, identifier in adapter._agy_entries:
        assert identifier.startswith("antigravity_skills/")


@pytest.mark.asyncio
async def test_agy_catalog_is_empty_without_a_bundle(adapter, tmp_path, monkeypatch):
    """No bundle directory means no /agy entries (the command is not registered)."""
    from tools import skills_tool

    monkeypatch.setattr(skills_tool, "SKILLS_DIR", tmp_path / "empty")

    adapter._refresh_agy_catalog_state()

    assert adapter._agy_entries == []


@pytest.mark.asyncio
async def test_agy_handler_rejects_unauthorized(adapter):
    """An unauthorized user gets no skill run and no catalog leak."""
    adapter._check_slash_authorization = AsyncMock(return_value=False)
    adapter._run_agy_skill = AsyncMock()
    _seed_agy(adapter)

    adapter._register_agy_slash(adapter._client.tree)
    # add_command() stores a Command object; the callback is what runs.
    command = adapter._client.tree.commands["agy"].callback
    interaction = SimpleNamespace(response=SimpleNamespace(send_message=AsyncMock()))

    await command(interaction, skill="architect", prompt="design a thing")

    adapter._run_agy_skill.assert_not_awaited()


@pytest.mark.asyncio
async def test_agy_handler_dispatches_the_selected_skill(adapter):
    """The selected skill is resolved to its identifier and run."""
    adapter._run_agy_skill = AsyncMock()
    _seed_agy(adapter)

    adapter._register_agy_slash(adapter._client.tree)
    command = adapter._client.tree.commands["agy"].callback
    interaction = SimpleNamespace(response=SimpleNamespace(send_message=AsyncMock()))

    await command(interaction, skill="architect", prompt="design a thing")

    adapter._run_agy_skill.assert_awaited_once_with(
        interaction, "antigravity_skills/architect", "design a thing",
    )


@pytest.mark.asyncio
async def test_agy_handler_rejects_unknown_skill(adapter):
    """An unknown skill name gets an ephemeral notice and runs nothing."""
    adapter._run_agy_skill = AsyncMock()
    _seed_agy(adapter)

    adapter._register_agy_slash(adapter._client.tree)
    command = adapter._client.tree.commands["agy"].callback
    send_message = AsyncMock()
    interaction = SimpleNamespace(response=SimpleNamespace(send_message=send_message))

    await command(interaction, skill="nope", prompt="x")

    adapter._run_agy_skill.assert_not_awaited()
    send_message.assert_awaited_once()
    assert send_message.await_args.kwargs["ephemeral"] is True



@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["loaded", "missing", "defer_timeout"])
async def test_agy_acknowledgment_and_skill_dispatch(adapter, monkeypatch, tmp_path, scenario):
    from gateway.platforms.base import MessageType
    from tools import skills_tool

    monkeypatch.setattr(skills_tool, "SKILLS_DIR", tmp_path)
    skill = tmp_path / "antigravity_skills" / "architect" / "SKILL.md"
    skill.parent.mkdir(parents=True)

    async def defer(*, ephemeral):
        if scenario != "missing":
            skill.write_text(
                "---\nname: architect\ndescription: Test architecture skill\n---\n\nTest skill content.\n",
                encoding="utf-8",
            )
        if scenario == "defer_timeout":
            raise TimeoutError("Discord did not acknowledge the defer")

    _seed_agy(adapter)
    adapter._register_agy_slash(adapter._client.tree)
    command = adapter._client.tree.commands["agy"].callback
    interaction = SimpleNamespace(
        channel=_FakeTextChannel(channel_id=123, name="general"),
        channel_id=123,
        guild_id=456,
        user=SimpleNamespace(id=42, name="Jezza", display_name="Jezza"),
        response=SimpleNamespace(defer=AsyncMock(side_effect=defer)),
        followup=SimpleNamespace(send=AsyncMock()),
        edit_original_response=AsyncMock(),
        delete_original_response=AsyncMock(),
    )
    adapter.handle_message = AsyncMock()

    await command(interaction, skill="architect", prompt="design a thing")

    adapter._check_slash_authorization.assert_awaited_once_with(interaction, "/agy")
    interaction.response.defer.assert_awaited_once_with(ephemeral=True)
    if scenario == "missing":
        adapter.handle_message.assert_not_awaited()
        interaction.edit_original_response.assert_awaited_once()
        interaction.delete_original_response.assert_not_awaited()
    else:
        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.await_args.args[0]
        assert event.message_type is MessageType.TEXT
        assert "Test skill content." in event.text
        assert "design a thing" in event.text
        interaction.edit_original_response.assert_not_awaited()
        if scenario == "defer_timeout":
            interaction.delete_original_response.assert_not_awaited()
        else:
            interaction.delete_original_response.assert_awaited_once()
