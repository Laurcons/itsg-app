import asyncio

asyncio.set_event_loop(asyncio.new_event_loop())

import os
from collections import OrderedDict

import discord
from dotenv import load_dotenv

import face_emotion
import text_emotion

load_dotenv()

intents = discord.Intents.default()
intents.message_content = True
bot = discord.Bot(intents=intents)

MOOD_WINDOW = 3
MOOD_THRESHOLD = 0.5

# text model uses "joy", face model uses "happiness"
UNIFIED_EMOTIONS = ["joy", "anger", "fear", "disgust", "neutral", "surprise", "sadness"]
NON_NEUTRAL_EMOTIONS = [e for e in UNIFIED_EMOTIONS if e != "neutral"]
_FACE_TO_UNIFIED = {"happiness": "joy"}


def _normalize_face_scores(scores: dict[str, float]) -> dict[str, float]:
    return {_FACE_TO_UNIFIED.get(k, k): v for k, v in scores.items()}


def _zero_scores() -> dict[str, float]:
    return {e: 0.0 for e in UNIFIED_EMOTIONS}


# message id -> { merged: dict[str, float], sources: list }
_message_cache: OrderedDict[int, dict] = OrderedDict()


@bot.event
async def on_ready():
    print(f"Logged in as {bot.user}")


def _update_message_cache(message_id: int, scores: dict[str, float]):
    if message_id not in _message_cache:
        _message_cache[message_id] = {"sources": [], "merged": _zero_scores()}
        while len(_message_cache) > MOOD_WINDOW:
            _message_cache.popitem(last=False)
    entry = _message_cache[message_id]
    entry["sources"].append(scores)
    n = len(entry["sources"])
    entry["merged"] = {
        e: sum(s[e] for s in entry["sources"]) / n for e in UNIFIED_EMOTIONS
    }


async def _check_mood_alert(guild: discord.Guild):
    if len(_message_cache) < MOOD_WINDOW:
        return

    merged_scores = [entry["merged"] for entry in _message_cache.values()]
    avg_scores = {
        e: sum(s[e] for s in merged_scores) / len(merged_scores)
        for e in NON_NEUTRAL_EMOTIONS
    }

    triggered = {e: avg for e, avg in avg_scores.items() if avg >= MOOD_THRESHOLD}
    if not triggered:
        print("Limits not reached \\/")
        print(avg_scores)
        return

    report_channel = discord.utils.get(guild.text_channels, name="mood-reports")
    if report_channel is None:
        print("Mood reports channel not found")
        return

    lines = [f"**Mood Alert** — the last {MOOD_WINDOW} messages in #general show elevated emotion:"]
    for emotion, avg in sorted(triggered.items(), key=lambda x: x[1], reverse=True):
        emoji = text_emotion.EMOJI_MAP.get(emotion, "")
        lines.append(f"  {emoji} **{emotion}**: {avg:.0%}")
    await report_channel.send("\n".join(lines))


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return

    is_general = getattr(message.channel, "name", None) == "general"

    # text
    text = message.content.strip()
    if text:
        label, _score = text_emotion.classify(text)
        emoji = text_emotion.EMOJI_MAP.get(label)
        if emoji:
            await message.add_reaction(emoji)

        if is_general:
            _update_message_cache(message.id, text_emotion.classify_all(text))

    # images
    for attachment in message.attachments:
        if not attachment.content_type or not attachment.content_type.startswith("image/"):
            continue

        image_bytes = await attachment.read()

        if is_general:
            face_scores_list = await asyncio.to_thread(
                face_emotion.detect_emotions_all, image_bytes
            )
            for face_scores in face_scores_list:
                _update_message_cache(message.id, _normalize_face_scores(face_scores))

            reacted = set()
            for face_scores in face_scores_list:
                top_emotion = max(face_scores, key=face_scores.get)  # type: ignore[arg-type]
                emoji = face_emotion.EMOJI_MAP.get(top_emotion)
                if emoji and emoji not in reacted:
                    await message.add_reaction(emoji)
                    reacted.add(emoji)
        else:
            emotions = await asyncio.to_thread(face_emotion.detect_emotions, image_bytes)
            reacted = set()
            for emotion in emotions:
                emoji = face_emotion.EMOJI_MAP.get(emotion)
                if emoji and emoji not in reacted:
                    await message.add_reaction(emoji)
                    reacted.add(emoji)

    if is_general and message.guild:
        await _check_mood_alert(message.guild)


bot.run(os.environ["DISCORD_TOKEN"])
