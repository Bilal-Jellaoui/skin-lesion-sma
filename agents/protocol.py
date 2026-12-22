"""Protocole de messages commun du SMA (voir docs/messages.md).

Tous les agents construisent, envoient, reçoivent et journalisent leurs messages
via ce module : le format reste identique partout (format figé).
"""
import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from spade.message import Message

REQUEST, INFORM, REFUSE, FAILURE = "request", "inform", "refuse", "failure"
PERFORMATIVES = {REQUEST, INFORM, REFUSE, FAILURE}

TYPES = {
    "ANALYZE_IMAGE", "CHECK_IMAGE", "IMAGE_VALID", "IMAGE_REJECTED",
    "CLASSIFY", "PREDICTION_RESULT", "EVALUATE_CONFIDENCE",
    "DECISION_RESULT", "REANALYZE", "FINAL_RESULT",
    "GENERATE_HEATMAP", "HEATMAP_RESULT",
    "SUBMIT_REVIEW", "LEARN_REVIEW", "REVIEW_RESULT", "REVIEW_REJECTED",
    "RESET_LEARNING", "LEARNING_RESET", "UPDATE_MODEL", "MODEL_UPDATED", "ERROR", "PING", "PONG",
}

LOG_FILE = Path("results/messages_log.jsonl")


def new_conversation_id() -> str:
    """Génère un identifiant de conversation unique (uuid4)."""
    return str(uuid.uuid4())


def bare_jid(msg: Message) -> str:
    """JID de l'expéditeur sans la ressource (pour répondre)."""
    return str(msg.sender).split("/")[0]


def build_message(to_jid, sender, receiver, performative, msg_type,
                  content, conversation_id) -> Message:
    """Construit un message SPADE avec le corps JSON commun."""
    if performative not in PERFORMATIVES:
        raise ValueError(f"Performative inconnue : {performative}")
    if msg_type not in TYPES:
        raise ValueError(f"Type inconnu : {msg_type}")
    body = {"conversation_id": conversation_id, "sender": sender,
            "receiver": receiver, "performative": performative,
            "type": msg_type, "content": content}
    msg = Message(to=to_jid)
    msg.set_metadata("performative", performative)
    msg.body = json.dumps(body, ensure_ascii=False)
    return msg


def parse_message(msg: Message) -> dict:
    """Décode le corps JSON ; lève ValueError si le format est invalide."""
    try:
        data = json.loads(msg.body)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corps de message non JSON : {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Le corps doit être un objet JSON")
    required = {"conversation_id", "sender", "receiver",
                "performative", "type", "content"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Champs manquants : {sorted(missing)}")
    return data


def log_message(data: dict, direction: str) -> None:
    """Journalise un message dans results/messages_log.jsonl (exigence F9)."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(),
             "direction": direction, **data}
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_log(conversation_id: str = None) -> list:
    """Relit le journal (pour Streamlit), éventuellement filtré par conversation."""
    if not LOG_FILE.exists():
        return []
    entries = []
    with LOG_FILE.open(encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if conversation_id is None or e.get("conversation_id") == conversation_id:
                entries.append(e)
    return entries


async def send(behaviour, msg: Message) -> None:
    """Envoie un message et le journalise."""
    await behaviour.send(msg)
    log_message(parse_message(msg), "sent")


async def recv(behaviour, timeout: float, conversation_id: str = None):
    """Attend un message valide (filtré par conversation_id si fourni).

    Retourne (msg, data) ou None en cas de timeout. Les messages invalides
    sont journalisés puis ignorés (aucun plantage).
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return None
        msg = await behaviour.receive(timeout=remaining)
        if msg is None:
            return None
        if not behaviour.agent.is_alive():
            return None  # agent arrêté : SPADE peut finir l'itération en cours, on l'ignore
        try:
            data = parse_message(msg)
        except ValueError as exc:
            log_message({"error": str(exc), "raw": str(msg.body)[:200]}, "invalid")
            continue
        log_message(data, "received")
        if conversation_id and data["conversation_id"] != conversation_id:
            continue
        return msg, data


async def reply(behaviour, request_msg, request_data, sender, performative,
                msg_type, content) -> None:
    """Répond à l'expéditeur d'une requête en gardant le conversation_id."""
    msg = build_message(bare_jid(request_msg), sender, request_data["sender"],
                        performative, msg_type, content,
                        request_data["conversation_id"])
    await send(behaviour, msg)
