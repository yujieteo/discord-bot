"""Paid Tier 1 Lyria 3.5 studio generator and -14 LUFS Opus masterer for ?parody.

Uses the Gemini Interactions API (``POST /v1beta/interactions`` with
``Api-Revision: 2026-05-20``) across a pool of Paid Tier 1 Google API keys
(isolated from the bot's Free-tier ``GEMINI_API_KEY``), then two-pass masters
every generated track to the exact 48 kHz stereo Ogg/Opus broadcast floor
(-14.0 LUFS, <= -1.5 dBTP) used by ``friendbot/parody.py``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any

import aiohttp

from friendbot.gemini_api import parse_retry_after
from friendbot.parody import PARODY_BY_KEY, parody_audio_dir

log = logging.getLogger(__name__)

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
DEFAULT_LYRIA_MODEL = "lyria-3.5"
CLIP_LYRIA_MODEL = "lyria-3-clip-preview"
DEFAULT_PAID_KEY_FILE = "~/.config/discord-bot/gemini-paid-keys"
LYRIA_TIMEOUT_SEC = 180.0
MASTER_TARGET_LUFS = -14.0
MASTER_TRUE_PEAK_DB = -1.5
MASTER_LRA = 7.0
MASTER_OPUS_BITRATE = "128k"

# Outgoing Lyria prompts must describe public-domain musical DNA and original
# Capyslop lyrics rather than naming copyrighted shows or characters.
FORBIDDEN_PROMPT_TERMS: tuple[str, ...] = (
    "spongebob",
    "squarepants",
    "patrick star",
    "squidward",
    "mickey mouse",
    "minnie mouse",
    "disney",
    "barney",
    "pinkfong",
    "bob the builder",
    "nickelodeon",
    "phineas",
    "ferb",
    "pokemon",
    "pokémon",
    "pikachu",
    "dora",
    "frozen",
    "elsa",
    "paw patrol",
    "ryder",
    "thomas the tank",
    "bluey",
    "heeler",
    "peppa pig",
    "scooby",
    "teen titans",
    "bill nye",
    "lion king",
    "little mermaid",
    "adventure time",
)


class ParodyStudioError(RuntimeError):
    """Base error for Paid Tier 1 Lyria generation or audio mastering."""


class PaidKeyExhaustedError(ParodyStudioError):
    """All configured Paid Tier 1 keys are unavailable, cooling down, or Free-tier."""


@dataclass(frozen=True, slots=True)
class StudioPromptSpec:
    """IP-clean Lyria 3.5 production brief for one Capyslop children's parody."""

    key: str
    model: str
    prompt: str
    min_duration_sec: float = 24.0
    max_duration_sec: float = 150.0


@dataclass(frozen=True, slots=True)
class GeneratedLyriaAudio:
    """Raw audio bytes and returned lyrics parsed from an Interactions response."""

    audio_bytes: bytes
    mime_type: str
    returned_lyrics: str
    interaction_id: str
    model: str
    key_index: int


@dataclass(frozen=True, slots=True)
class StudioAudioMetrics:
    """External ffprobe + ffmpeg ebur128 verification telemetry for a studio OGG."""

    codec_name: str
    sample_rate: int
    channels: int
    duration_sec: float
    bit_rate: int
    integrated_lufs: float
    true_peak_db: float
    size_bytes: int


STUDIO_PROMPTS: dict[str, StudioPromptSpec] = {
    "spongebob": StudioPromptSpec(
        key="spongebob",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A joyful, boisterous children's cartoon TV theme song in the style of "
            "a classic upbeat nautical sea shanty in G major at 118 BPM, lasting "
            "about 60 seconds. Instruments: lively accordion, bouncy ukulele, "
            "plucked upright bass, rhythmic deck stomps and handclaps, bright "
            "brass stabs, tambourine, and a playful bosun's whistle and slide "
            "flute flourish at the end. Vocals: a gruff, cheerful pirate captain "
            "announcer leading energetic call-and-response shouts with an "
            "enthusiastic, giggling kids' chorus shouting back in unison. Crisp, "
            "bright Saturday-morning TV studio mix.\n\n"
            "[0:00 - 0:10] Spoken Pirate Intro over rolling waves and accordion\n"
            "[0:10 - 0:46] Shanty Call-and-Response Verses and Shout Chorus\n"
            "[0:46 - 1:00] Big Finale Chants and Playful Whistle Flourish\n\n"
            "Lyrics:\n"
            "[Intro]\n"
            "Are ya ready, chat?!\n"
            "Aye-aye, Grandpa!\n"
            "I can't hear you!\n"
            "AYE-AYE, GRANDPA!\n"
            "Oooooooooh!\n\n"
            "[Verse 1]\n"
            "Who soaks in a hot spring right under the tree?\n"
            "CAP-Y-SLOP POND-PANTS!\n"
            "Round and brown and sleepy is he!\n"
            "CAP-Y-SLOP POND-PANTS!\n"
            "With a big bright orange right on his nose!\n"
            "CAP-Y-SLOP POND-PANTS!\n"
            "And warm little bubbles right by his toes!\n"
            "CAP-Y-SLOP POND-PANTS!\n\n"
            "[Verse 2]\n"
            "If cozy pond nonsense be something ye wish!\n"
            "CAP-Y-SLOP POND-PANTS!\n"
            "Then hop in the voice chat and flop like a fish!\n"
            "CAP-Y-SLOP POND-PANTS!\n"
            "Grandpa, Pip, Mabel, Pebble, Karen are here!\n"
            "CAP-Y-SLOP POND-PANTS!\n"
            "So drop your anchor and let out a cheer!\n"
            "CAP-Y-SLOP POND-PANTS!\n\n"
            "[Outro]\n"
            "Ready!\n"
            "Capyslop Pondpants! Capyslop Pondpants! Capyslop Pondpants!\n"
            "CAP-Y-SLOP... POND-PANTS! Ahahahahaha!"
        ),
    ),
    "babyshark": StudioPromptSpec(
        key="babyshark",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A hyper-catchy, super-bright preschool dance sing-along song in G major "
            "at 116 BPM, lasting about 60 seconds. Instruments: bubbly xylophone and "
            "glockenspiel melody, punchy upbeat kids' synth-pop bass, handclaps, "
            "bouncy four-on-the-floor kick drum, playful marimba, and cheerful brass "
            "hits. Vocals: bright, friendly female kids'-show singer paired with a "
            "joyful children's choir doing crisp rhythmic 'doo-doo, doo-doo, doo-doo' "
            "hooks, building energy with each character verse and speeding up slightly "
            "for the big finale.\n\n"
            "[0:00 - 0:06] Bright synth-marimba count-in and splash\n"
            "[0:06 - 0:48] Character verses building energy one by one\n"
            "[0:48 - 1:00] Fast party chorus and cheerful cheering outro\n\n"
            "Lyrics:\n"
            "[Intro]\n"
            "One, two, three, splash!\n\n"
            "[Verse 1]\n"
            "Pebble Capy, doo-doo, doo-doo, doo-doo!\n"
            "Pebble Capy, doo-doo, doo-doo, doo-doo!\n"
            "Pebble Capy, doo-doo, doo-doo, doo-doo!\n"
            "Pebble Capy! (Eep, eep!)\n\n"
            "[Verse 2]\n"
            "Mabel Capy, doo-doo, doo-doo, doo-doo!\n"
            "Mabel Capy, doo-doo, doo-doo, doo-doo!\n"
            "Pip the Maker, doo-doo, doo-doo, doo-doo!\n"
            "Pip the Maker!\n\n"
            "[Verse 3]\n"
            "Karen Inspector, doo-doo, doo-doo, doo-doo!\n"
            "Karen Inspector, doo-doo, doo-doo, doo-doo!\n"
            "Grandpa Capy, doo-doo, doo-doo, doo-doo!\n"
            "Grandpa Capy! (Ooh, warm water!)\n\n"
            "[Chorus]\n"
            "Let's go soak, doo-doo, doo-doo, doo-doo!\n"
            "Boop the nose, doo-doo, doo-doo, doo-doo!\n"
            "Hop in voice, doo-doo, doo-doo, doo-doo!\n"
            "Capyslop!\n\n"
            "[Outro]\n"
            "Safe in voice, doo-doo, doo-doo, doo-doo!\n"
            "Capyslop, doo-doo, doo-doo, doo-doo!\n"
            "It's the pond, doo-doo, doo-doo, doo-doo!\n"
            "Yeah, we're done! (Yay!)"
        ),
    ),
    "wheels": StudioPromptSpec(
        key="wheels",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A sunny, classic preschool nursery-rhyme sing-along song in F major at "
            "112 BPM, lasting about 60 seconds. Instruments: bright acoustic guitar, "
            "bouncy upright piano, tuba oom-pah bass, glockenspiel doubling the "
            "sing-along melody, crisp snare-brush march groove, woodblock clicks, "
            "and playful cartoon sound-effect accents. Vocals: warm, smiling kids' "
            "music teacher with an excited children's chorus singing along cleanly "
            "with clear diction on every sound-effect word.\n\n"
            "[0:00 - 0:06] Cheerful piano and glockenspiel pickup\n"
            "[0:06 - 0:50] Four bouncy character sing-along verses\n"
            "[0:50 - 1:00] Big tutti sing-along chorus and happy bell finish\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "The capys in the pond go splash, splash, splash,\n"
            "Splash, splash, splash! Splash, splash, splash!\n"
            "The capys in the pond go splash, splash, splash,\n"
            "All through the voice chat!\n\n"
            "[Verse 2]\n"
            "The orange on his head goes bob, bob, bob,\n"
            "Bob, bob, bob! Bob, bob, bob!\n"
            "The orange on his head goes bob, bob, bob,\n"
            "All through the voice chat!\n\n"
            "[Verse 3]\n"
            "Pip's brass gears go clank, clank, clank,\n"
            "Pebble's tiny paws go eep, eep, eep,\n"
            "Karen with her clipboard goes check, check, check,\n"
            "All through the voice chat!\n\n"
            "[Verse 4]\n"
            "Grandpa in the tub goes zzz, zzz, zzz,\n"
            "Mabel's shiny stones go clink, clink, clink,\n"
            "Capyslop friends all say come on in,\n"
            "All through the voice chat!\n\n"
            "[Outro]\n"
            "The capys in the pond go splash, splash, splash,\n"
            "All through the voice chat! (Splash! Hooray!)"
        ),
    ),
    "bob": StudioPromptSpec(
        key="bob",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A high-energy, super-catchy British-style children's TV workshop theme "
            "song in C major at 128 BPM, lasting about 60 seconds. Instruments: "
            "punchy horn section with trumpets and trombones, upbeat bouncy snare "
            "and tambourine groove, bright electric rhythm guitar, cheerful Hammond "
            "organ, and punchy electric bass. Vocals: an enthusiastic, friendly "
            "male kids'-show host doing bold shout-along call-and-response with a "
            "loud, joyful children's choir shouting 'YES WE CAN!' on the beat.\n\n"
            "[0:00 - 0:06] Punchy brass fanfare and drum fill\n"
            "[0:06 - 0:24] Call-and-response theme hook\n"
            "[0:24 - 0:44] Crew roll-call verse and workshop bridge\n"
            "[0:44 - 1:00] Explosive final call-and-response chorus and horn stab\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "Pip the Capy! (Can we build it?)\n"
            "Pip the Capy! (YES WE CAN!)\n"
            "Pip the Capy! (Can we fix it?)\n"
            "Pip the Capy! (YES WE CAN!)\n\n"
            "[Verse 1]\n"
            "Grandpa, Mabel, Pebble, Karen too,\n"
            "Building warm hot tubs with the Capyslop crew!\n"
            "Brass goggles gleaming and a soggy sketch pad,\n"
            "Tinkering contraptions till the pond's super rad!\n\n"
            "[Chorus]\n"
            "Pip the Capy! (Can we build it?)\n"
            "Pip the Capy! (YES WE CAN!)\n"
            "Pip the Capy! (Can we fix it?)\n"
            "Pip the Capy! (YES WE CAN!)\n\n"
            "[Bridge]\n"
            "Melons stacked high and the spring running hot,\n"
            "Hop in the voice chat and give it a shot!\n"
            "When there's a wobble or a leaky little spout,\n"
            "Capyslop crew is gonna figure it out!\n\n"
            "[Outro]\n"
            "Pip the Capy! (Can we build it?)\n"
            "Pip the Capy! (YES WE CAN!)\n"
            "Capyslop crew! (YES WE CAN!)"
        ),
    ),
    "oldmacdonald": StudioPromptSpec(
        key="oldmacdonald",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A lively, cheerful children's barnyard sing-along song in G major at "
            "116 BPM, lasting about 60 seconds. Instruments: bright strumming banjo, "
            "playful fiddle, bouncing upright bass, acoustic guitar, washboard "
            "percussion, handclaps, and warm wooden marimba. Vocals: an upbeat, "
            "grinning folk kids'-show singer leading a joyful group of kids singing "
            "big 'E-I-E-I-O!' choruses and silly sound effects together.\n\n"
            "[0:00 - 0:06] Bright banjo and fiddle pickup\n"
            "[0:06 - 0:48] Three fun pond-critter verses with E-I-E-I-O hooks\n"
            "[0:48 - 1:00] Fast celebratory finale verse and banjo sting\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "Old Capyslop had a pond, E-I-E-I-O!\n"
            "And in that pond he had some slop, E-I-E-I-O!\n"
            "With a boop-boop here and a splash-splash there,\n"
            "Here a boop, there a splash, orange in the air!\n"
            "Old Capyslop had a pond, E-I-E-I-O!\n\n"
            "[Verse 2]\n"
            "Old Capyslop had a pond, E-I-E-I-O!\n"
            "And in that pond he had a Pebble, E-I-E-I-O!\n"
            "With an eep-eep here and a mweep-mweep there,\n"
            "Here an eep, there a mweep, tiny paws everywhere!\n"
            "Old Capyslop had a pond, E-I-E-I-O!\n\n"
            "[Verse 3]\n"
            "Old Capyslop had a pond, E-I-E-I-O!\n"
            "And in that pond he had a Pip and Karen, E-I-E-I-O!\n"
            "With a clank-clank here and a check-check there,\n"
            "Grandpa naps, Mabel claps, melons left to spare!\n"
            "Old Capyslop had a pond, E-I-E-I-O!\n\n"
            "[Outro]\n"
            "Hop in voice and say hello, E-I-E-I-O!\n"
            "Old Capyslop had a pond, E-I-E-I-O! (Splash! Yeehaw!)"
        ),
    ),
    "phineas": StudioPromptSpec(
        key="phineas",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A super-fast, joyful 2000s Saturday-morning cartoon pop-punk theme song "
            "in D major at 156 BPM, lasting about 60 seconds. Instruments: crunchy "
            "upbeat pop-punk electric guitars, driving punchy drums with fast fills, "
            "bouncy electric bass, bright handclaps, and cheeky power-chord stops. "
            "Vocals: an energetic, grinning youthful male pop-punk singer with bright "
            "gang-vocal shouts and a comic spoken interjection at the very end.\n\n"
            "[0:00 - 0:06] Fast power-chord guitar intro and drum fill\n"
            "[0:06 - 0:26] Rapid-fire opening verse building to 'LIKE MAYBE!'\n"
            "[0:26 - 0:48] Rapid list of silly pond inventions with gang shouts\n"
            "[0:48 - 1:00] Big anthem finale and dramatic comic shout\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "There's a hundred and four days of capy vacation,\n"
            "And chores come along just to end it,\n"
            "So the annual problem for our pond generation,\n"
            "Is finding a good way to spend it...\n"
            "(Drum stop, shouted) LIKE MAYBE!\n\n"
            "[Verse 2]\n"
            "Building a hot tub, or juggling an orange,\n"
            "Or climbing up Grandpa's big chair!\n"
            "Finding a pebble that doesn't exist,\n"
            "(Hey!) Or giving a melon a glare!\n"
            "Surfing a puddle, inventing a toaster,\n"
            "Or checking out Mabel's cool stones!\n"
            "(Look at that button!) Playing some Wordle,\n"
            "Or painting a capy, or making Karen groan!\n"
            "(Karen shouts: EXCUSE ME!)\n\n"
            "[Chorus]\n"
            "As you can see there's a whole lot of slop\n"
            "To do before evening falls! (Come on, Pip!)\n"
            "So stick with us 'cause Pip and Capyslop\n"
            "Are gonna soak it all!\n"
            "So stick with us 'cause Pip and Capyslop\n"
            "Are gonna soak it all!\n\n"
            "[Outro]\n"
            "(Guitar ring-out, dramatic spoken shout) GRANDPA! "
            "Pip and Capyslop are making a title sequence! (Final power chord)"
        ),
    ),
    "pokemon": StudioPromptSpec(
        key="pokemon",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "An epic, triumphant late-90s kids' adventure anime rock theme song in "
            "C major and A minor at 144 BPM, lasting about 65 seconds. Instruments: "
            "soaring overdriven electric guitar riffs, dramatic synth brass fanfare, "
            "driving rock drums with tom fills, melodic piano arpeggios in the verse, "
            "and huge stadium-rock power chords in the chorus. Vocals: a heroic, "
            "passionate male rock tenor belting with huge energy and soaring harmony "
            "backing vocals shouting the title hook.\n\n"
            "[0:00 - 0:08] Heroic rock guitar riff and snare build\n"
            "[0:08 - 0:30] Dramatic climbing verse and pre-chorus\n"
            "[0:30 - 0:52] Explosive soaring chorus with gang harmonies\n"
            "[0:52 - 1:05] Guitar solo stab and triumphant final title belt\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "I wanna be the very chill,\n"
            "Like no pig ever was!\n"
            "To boop them is my real test,\n"
            "To soak them is my cause!\n\n"
            "[Pre-Chorus]\n"
            "I will wander through the pond,\n"
            "Searching far and wide!\n"
            "Every orange on my head,\n"
            "The warmth that is inside!\n\n"
            "[Chorus]\n"
            "CAPYSLOP! (Gotta boop 'em all!)\n"
            "It's you and me,\n"
            "In the voice chat destiny!\n"
            "CAPYSLOP! Oh, you're my best friend,\n"
            "In a warm spring we defend!\n"
            "CAPYSLOP! (Gotta boop 'em all!)\n"
            "A heart so chill,\n"
            "Our melons give us the thrill!\n"
            "You feed me and I'll soak with you,\n"
            "CAP-Y-SLOP!\n\n"
            "[Outro]\n"
            "Gotta boop 'em all! Gotta boop 'em all!\n"
            "CAPYSLOP! (Big soaring electric guitar finale)"
        ),
    ),
    "dora": StudioPromptSpec(
        key="dora",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A super-bouncy, festive preschool adventure TV theme song with joyful "
            "Latin-pop percussion in G major at 124 BPM, lasting about 60 seconds. "
            "Instruments: lively conga drums, bright marimba, upbeat acoustic guitar "
            "strums, festive brass horn stabs, shaker, cheerful handclaps, and bouncy "
            "electric bass. Vocals: a bright, cheerful young female kids'-show host "
            "doing playful rhythmic chants and interactive call-and-response with an "
            "excited children's chorus.\n\n"
            "[0:00 - 0:08] Bouncy conga and horn chant intro\n"
            "[0:08 - 0:26] Catchy title hook and crew adventure verse\n"
            "[0:26 - 0:46] Interactive call-and-response chorus\n"
            "[0:46 - 1:00] Celebratory bilingual cheer and horn finale\n\n"
            "Lyrics:\n"
            "[Intro]\n"
            "Ca-Ca-Ca-Ca-Capyslop!\n"
            "Ca-Ca-Ca-Ca-Capyslop!\n"
            "Capy! Capy! Capy the Explorer!\n\n"
            "[Verse 1]\n"
            "Mabel's satchel packed with melons and stones,\n"
            "Pip's got goggles and shiny brass drones!\n"
            "Pebble squeaks and Grandpa brings the warm tea,\n"
            "Grab your orange and come along with me!\n\n"
            "[Chorus]\n"
            "Come on, vamanos! Everybody let's go!\n"
            "Come on, let's get to it, I know that we can soak it!\n"
            "Where are we going? (Kids shout: THE HOT SPRING!)\n"
            "Where are we going? (Kids shout louder: THE VOICE CHAT!)\n\n"
            "[Verse 2]\n"
            "Karen's got her clipboard checking the queue,\n"
            "Wait a second — Karen, no clipping the crew!\n"
            "(Spoken kids chant) Karen no clipping! Karen no clipping!\n"
            "(Funny groan) Oh, fine!\n\n"
            "[Outro]\n"
            "Ca-Ca-Ca-Ca-Capyslop! Capy the Explorer!\n"
            "We did it! Lo hicimos! Yay, Capyslop! (Festive brass hit)"
        ),
    ),
    "letitgo": StudioPromptSpec(
        key="letitgo",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A sweeping, dramatic animated-musical Broadway power ballad in F major "
            "at 132 BPM, lasting about 65 seconds. Instruments: sparkling crystalline "
            "piano arpeggios building into lush sweeping orchestral strings, booming "
            "cinematic timpani and cymbal swells, warm brass, and a soaring full-band "
            "rock-orchestral chorus. Vocals: a powerful, crystal-clear Broadway "
            "female soprano belting with theatrical emotion, playful deadpan majesty, "
            "and a massive held high-note finale.\n\n"
            "[0:00 - 0:12] Sparkling solo piano and soft theatrical vocal\n"
            "[0:12 - 0:24] Swelling strings and drum build into chorus\n"
            "[0:24 - 0:52] Huge soaring Broadway power-ballad chorus\n"
            "[0:52 - 1:05] Dramatic high-note climax and gentle cheeky ending\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "The steam glows bright on the water tonight,\n"
            "Not a ripple to be seen.\n"
            "A kingdom of warm pond bubbles,\n"
            "And Grandpa reigns serene.\n\n"
            "[Pre-Chorus]\n"
            "Don't let them rush, don't let them fret,\n"
            "Be the chillest capybara yet!\n"
            "Balance that orange, don't let it slip —\n"
            "Well, now let's take a dip!\n\n"
            "[Chorus]\n"
            "Let it soak, let it soak!\n"
            "Can't hold this capy back anymore!\n"
            "Let it soak, let it soak!\n"
            "Balance that orange and chill by the shore!\n"
            "I don't care what Karen's clipboard's going to say,\n"
            "Let the bubbles rage on!\n"
            "The warm pond never bothered Capyslop anyway!\n\n"
            "[Outro]\n"
            "Here I float in the light of the screen!\n"
            "Let the bubbles rage on!\n"
            "(Soft, deadpan theatrical whisper) "
            "The warm pond never bothered Capyslop anyway."
        ),
    ),
    "twinkle": StudioPromptSpec(
        key="twinkle",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A gentle, cozy, whimsical children's bedtime lullaby in C major at "
            "102 BPM, lasting about 55 seconds. Instruments: sparkling music-box "
            "celesta, soft glockenspiel doubling the iconic lullaby melody, warm "
            "fingerpicked acoustic guitar, mellow harp arpeggios, soft brushed snare, "
            "and warm cushioned strings. Vocals: a sweet, soothing storybook singer "
            "joined softly by a gentle children's chorus humming and singing in warm "
            "two-part harmony.\n\n"
            "[0:00 - 0:08] Sparkling music-box celesta and harp intro\n"
            "[0:08 - 0:42] Three cozy bedtime verses with warm harmonies\n"
            "[0:42 - 0:55] Soft lullaby reprise and gentle celesta fade-out\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "Twinkle, twinkle, Capyslop,\n"
            "With an orange right on top.\n"
            "Soaking warm inside the stream,\n"
            "Floating in a melon dream.\n"
            "Twinkle, twinkle, Capyslop,\n"
            "Please don't let the citrus drop.\n\n"
            "[Verse 2]\n"
            "Grandpa snores and Pebble peeps,\n"
            "Mabel's shiny button sleeps.\n"
            "Pip sets down his little wrench,\n"
            "Karen naps upon the bench.\n"
            "Twinkle, twinkle, Capyslop,\n"
            "Coziest pond crew at the top.\n\n"
            "[Outro]\n"
            "Twinkle, twinkle, Capyslop,\n"
            "Please don't let the citrus drop."
        ),
    ),
    "pawpatrol": StudioPromptSpec(
        key="pawpatrol",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A super-energetic, bright pop-rock children's rescue-team TV theme "
            "song in G major at 148 BPM, lasting about 60 seconds. Instruments: "
            "punchy upbeat power-pop electric guitars, driving drums, bouncy bass, "
            "bright synth brass hits, and handclaps. Vocals: an enthusiastic male "
            "pop-rock kids'-show singer backed by a joyful shouting kids' choir "
            "chanting the team name in crisp call-and-response.\n\n"
            "[0:00 - 0:06] Energetic guitar riff and drum count-in\n"
            "[0:06 - 0:24] High-energy title chant chorus\n"
            "[0:24 - 0:46] Heroic pond-crew roll-call verse\n"
            "[0:46 - 1:00] Big final chorus and triumphant guitar ending\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "Capy Patrol! Capy Patrol!\n"
            "We'll be there on the double!\n"
            "Whenever there's a chilly tub\n"
            "Right in the voice chat!\n"
            "Grandpa and his capy crew\n"
            "Will splash in and fix that!\n\n"
            "[Verse 1]\n"
            "Pip, Mabel, Pebble, Karen, Capyslop too!\n"
            "Yeah, we're on the way!\n"
            "No pond's too big, no pig's too small!\n"
            "Capy Patrol, we're on a roll!\n\n"
            "[Chorus]\n"
            "So here we go! Capy Patrol!\n"
            "Whoa-oh-oh! Capy Patrol!\n"
            "Whoa-oh-oh-oh! Capy Patrol!\n"
            "Bring an orange, bring a melon,\n"
            "Hop in voice chat, hear us yellin'!\n"
            "Capy Patrol! Capy Patrol!\n\n"
            "[Outro]\n"
            "No pond's too big, no pig's too small!\n"
            "Capy Patrol, we're on a roll! Yeah!"
        ),
    ),
    "thomas": StudioPromptSpec(
        key="thomas",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A joyful, bouncy British children's railway-engine TV roll-call theme "
            "song in F major at 130 BPM, lasting about 60 seconds. Instruments: "
            "chugging train-rhythm snare and hi-hat, playful brass trumpets and "
            "tuba oom-pah bass, bright glockenspiel, cheerful train whistle toots, "
            "and bouncy honky-tonk piano. Vocals: a smiling, articulate children's "
            "choir singing the upbeat counting roll-call melody in crisp unison.\n\n"
            "[0:00 - 0:06] Train whistle toot and brass chug-chug intro\n"
            "[0:06 - 0:26] Bouncy counting chorus\n"
            "[0:26 - 0:46] Character roll-call verse\n"
            "[0:46 - 1:00] Big final chorus and cheerful whistle blast\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "They're two, they're four, they're six, they're eight,\n"
            "Soaking hot tubs, feeling great!\n"
            "Orange and melon, steam and chat,\n"
            "All with different snacks to grab!\n"
            "Round and chill and cozy too,\n"
            "Capyslop and his friends, toot-toot!\n\n"
            "[Verse 1]\n"
            "Grandpa, he's the wise old one,\n"
            "Pip builds gadgets just for fun!\n"
            "Mabel keeps smooth stones so clean,\n"
            "Pebble's the smallest pig you've seen!\n"
            "Karen checks the water heat,\n"
            "Capyslop makes the pond complete!\n\n"
            "[Chorus]\n"
            "They're two, they're four, they're six, they're eight,\n"
            "Soaking hot tubs, feeling great!\n"
            "Orange and melon, steam and chat,\n"
            "Hop in voice right where we're at!\n\n"
            "[Outro]\n"
            "Round and chill and cozy too,\n"
            "Capyslop and his friends, toot-toot!"
        ),
    ),
    "bluey": StudioPromptSpec(
        key="bluey",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A super-quirky, playful, bouncy Australian preschool cartoon dance "
            "theme song in C major at 128 BPM, lasting about 55 seconds. "
            "Instruments: skipping pizzicato bassline, cheerful bright melodica "
            "and xylophone melody, crisp funky drums, bouncy brass horn stabs, "
            "and sudden hilarious musical freeze-stops between exuberant family "
            "name shoutouts. Vocals: purely joyful shouted family-style character "
            "names during crisp musical freeze-breaks, building to an ecstatic "
            "final cheer.\n\n"
            "[0:00 - 0:10] Playful skipping bass and xylophone dance groove\n"
            "[0:10 - 0:44] Musical dance breaks with sudden stops for name shouts\n"
            "[0:44 - 0:55] Big brass dance build and ecstatic final shout\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "Da-da-da-da, da-da-da-da!\n"
            "GRANDPA!\n"
            "Da-da-da-da, da-da-da-da!\n"
            "KAREN!\n"
            "Da-da-da-da, da-da-da-da!\n"
            "MABEL!\n"
            "Da-da-da-da, da-da-da-da!\n"
            "PIP!\n\n"
            "[Verse 2]\n"
            "Da-da-da-da, da-da-da-da!\n"
            "PEBBLE!\n"
            "Da-da-da-da, da-da-da-da!\n"
            "ORANGE!\n"
            "Da-da-da-da, da-da-da-da!\n"
            "MELON!\n\n"
            "[Outro]\n"
            "Da-da-da-da, da-da-da-da-da-da!\n"
            "CAPYSLOP! Yay!"
        ),
    ),
    "peppa": StudioPromptSpec(
        key="peppa",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A cheeky, bouncy British preschool storybook theme song in G major at "
            "122 BPM, lasting about 55 seconds. Instruments: playful pizzicato "
            "strings, cheerful tuba bounce, bright xylophone and glockenspiel "
            "scales, light snare brushes, and cute comic splash accents. Vocals: "
            "a cheerful, bright young cartoon voice introducing the family with "
            "giggles, joined by a happy kids' chorus singing about jumping in "
            "warm hot springs.\n\n"
            "[0:00 - 0:08] Cheeky pizzicato and xylophone theme melody\n"
            "[0:08 - 0:26] Playful character introductions with giggles\n"
            "[0:26 - 0:46] Bouncy hot-spring puddle chorus\n"
            "[0:46 - 0:55] Happy family laugh and bright xylophone finale\n\n"
            "Lyrics:\n"
            "[Intro]\n"
            "Hello! I'm Capyslop the water pig!\n"
            "This is little Pebble! Eep, eep!\n"
            "This is Mabel, this is Pip, and this is Grandpa!\n\n"
            "[Chorus]\n"
            "Jumping up and down in warm hot springs!\n"
            "Splash, splash, splash, splash, splash!\n"
            "Jumping up and down in warm hot springs!\n"
            "Splash, splash, splash, splash, splash!\n\n"
            "[Verse 1]\n"
            "If you jump in warm hot springs,\n"
            "You must put an orange on your head!\n"
            "Karen checks the bubbles, Grandpa takes a nap,\n"
            "Mabel brings a shiny stone, Pip gives a big clap!\n\n"
            "[Outro]\n"
            "Everyone loves jumping up and down in warm hot springs!\n"
            "Hop in voice chat with Capyslop! Splash! Hahaha!"
        ),
    ),
    "rowboat": StudioPromptSpec(
        key="rowboat",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A sunny, joyful preschool sing-along round in C major at 118 BPM, "
            "lasting about 60 seconds. Instruments: bright strumming ukulele, "
            "warm acoustic guitar, bouncy marimba, glockenspiel, upright bass, "
            "and gentle splashing water percussion. Vocals: cheerful children's "
            "choir singing the classic rocking melody first in unison, then "
            "layering into a fun two-part singing round with playful shouts.\n\n"
            "[0:00 - 0:06] Bright ukulele and marimba rocking intro\n"
            "[0:06 - 0:34] Classic unison sing-along verses\n"
            "[0:34 - 0:52] Fun layered two-part singing round\n"
            "[0:52 - 1:00] Big cheerful unison finale and splash\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "Row, row, row your tub,\n"
            "Gently down the stream!\n"
            "Merrily, merrily, merrily, merrily,\n"
            "Life is a melon dream!\n\n"
            "[Verse 2]\n"
            "Row, row, row your tub,\n"
            "Right past Grandpa's dock!\n"
            "If you see a Capyslop,\n"
            "Don't forget to boop! Boop!\n\n"
            "[Verse 3]\n"
            "Row, row, row your tub,\n"
            "With Pebble and with Pip!\n"
            "Mabel's got the shiny stones,\n"
            "So come and take a dip!\n\n"
            "[Outro]\n"
            "Row, row, row your tub,\n"
            "Into the voice chat stream!\n"
            "Merrily, merrily, merrily, merrily,\n"
            "Capyslop is a dream!"
        ),
    ),
    "happy": StudioPromptSpec(
        key="happy",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "An ultra-cheerful, interactive preschool clapping sing-along song in "
            "F major at 120 BPM, lasting about 60 seconds. Instruments: bright "
            "upright piano, bouncy tuba and acoustic bass, crisp snare march, "
            "loud rhythmic handclaps on every action beat, glockenspiel, and "
            "playful cartoon boop percussion. Vocals: an enthusiastic, smiling "
            "kids'-show host leading a loud, excited children's choir shouting "
            "every action together.\n\n"
            "[0:00 - 0:06] Bright piano and clap-clap intro\n"
            "[0:06 - 0:46] Three interactive action verses with crisp claps\n"
            "[0:46 - 1:00] Fast do-all-three finale verse and big cheer\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "If you're capy and you know it, boop your nose! Boop, boop!\n"
            "If you're capy and you know it, boop your nose! Boop, boop!\n"
            "If you're capy and you know it, then your orange will surely show it,\n"
            "If you're capy and you know it, boop your nose! Boop, boop!\n\n"
            "[Verse 2]\n"
            "If you're capy and you know it, splash the pond! Splash, splash!\n"
            "If you're capy and you know it, splash the pond! Splash, splash!\n"
            "If you're capy and you know it, then your whiskers surely show it,\n"
            "If you're capy and you know it, splash the pond! Splash, splash!\n\n"
            "[Verse 3]\n"
            "If you're capy and you know it, shout Capyslop! CAPYSLOP!\n"
            "If you're capy and you know it, shout Capyslop! CAPYSLOP!\n"
            "If you're capy and you know it, hop in voice and let us know it,\n"
            "If you're capy and you know it, shout Capyslop! CAPYSLOP!\n\n"
            "[Outro]\n"
            "If you're capy and you know it, do all three!\n"
            "Boop, boop! Splash, splash! CAPYSLOP! Hooray!"
        ),
    ),
    "bingo": StudioPromptSpec(
        key="bingo",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A super-catchy, high-energy folk children's clapping and spelling "
            "song in D major at 124 BPM, lasting about 60 seconds. Instruments: "
            "bright acoustic guitar, bouncy banjo, upright bass, crisp snare drum, "
            "glockenspiel, and punchy rhythmic handclaps replacing letters in each "
            "chorus. Vocals: an upbeat kids' folk singer and a loud, joyful "
            "children's choir clearly spelling C-A-P-Y-O and clapping on beat.\n\n"
            "[0:00 - 0:06] Bright banjo and clap pickup\n"
            "[0:06 - 0:46] Three escalating spell-and-clap verses\n"
            "[0:46 - 1:00] Fast full-spell celebratory finale\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "There was a pond that had a pig,\n"
            "And Capy was his name-o!\n"
            "See, Ay, Pee, Why, Oh!\n"
            "See, Ay, Pee, Why, Oh!\n"
            "See, Ay, Pee, Why, Oh!\n"
            "And Capy was his name-o!\n\n"
            "[Verse 2]\n"
            "He wears an orange on his head,\n"
            "And Capy was his name-o!\n"
            "Clap! Ay, Pee, Why, Oh!\n"
            "Clap! Ay, Pee, Why, Oh!\n"
            "Clap! Ay, Pee, Why, Oh!\n"
            "And Capy was his name-o!\n\n"
            "[Verse 3]\n"
            "With Grandpa, Pip, and Mabel too,\n"
            "And Capy was his name-o!\n"
            "See, Ay, Pee, Why, Oh!\n"
            "See, Ay, Pee, Why, Oh!\n"
            "See, Ay, Pee, Why, Oh!\n"
            "And Capy was his name-o!\n\n"
            "[Outro]\n"
            "Come hop in voice and join the crew,\n"
            "And Capy is his name-o!\n"
            "See, Ay, Pee, Why, Oh!\n"
            "And Capyslop's his name-o! Yay!"
        ),
    ),
    "scooby": StudioPromptSpec(
        key="scooby",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A groovy, retro 1969 Saturday-morning mystery cartoon bubblegum-rock "
            "theme song in G major at 142 BPM, lasting about 60 seconds. "
            "Instruments: swinging vintage electric guitar, bouncy Farfisa organ, "
            "walking retro bass, punchy tambourine and snare beat, and cheeky "
            "brass stabs. Vocals: bright, cheerful 60s pop-rock male lead with "
            "bouncy doo-wop backing harmonies.\n\n"
            "[0:00 - 0:06] Groovy vintage organ and surf-rock guitar intro\n"
            "[0:06 - 0:46] Bouncy mystery-chase verses and hook\n"
            "[0:46 - 1:00] Big swinging finale and cheeky vocal sign-off\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "Capyslop, where are you?\n"
            "We got some soaking to do now!\n"
            "Capyslop, where are you?\n"
            "We need some boops from you now!\n\n"
            "[Verse 1]\n"
            "Come on Capyslop, I see you,\n"
            "Pretending you got a shiver!\n"
            "But you're not fooling me,\n"
            "'Cause I can see that orange by the river!\n"
            "You know we got a warm hot tub to find,\n"
            "So Capyslop, get ready for your soak!\n"
            "Don't hold back, and Capyslop,\n"
            "If you come through, you're gonna get a melon snack!\n\n"
            "[Chorus]\n"
            "Capyslop, here are you!\n"
            "You're ready and you're willing!\n"
            "Grandpa, Pip, Mabel, Pebble, Karen too,\n"
            "Hop in the voice chat chilling!\n\n"
            "[Outro]\n"
            "Capyslop, where are you?\n"
            "Right in the pond, woohoo!"
        ),
    ),
    "teentitans": StudioPromptSpec(
        key="teentitans",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A blistering, super-catchy upbeat J-pop punk animated superhero TV "
            "theme song in D major at 152 BPM, lasting about 60 seconds. "
            "Instruments: fast driving pop-punk electric guitars, explosive drums, "
            "bouncy bass, bright synth-pop leads, and crisp handclaps. Vocals: "
            "hyper-energetic youthful female pop-rock duo singing fast tight "
            "harmonies and shouting big call-and-response title cheers.\n\n"
            "[0:00 - 0:06] Fast punk guitar riff and energetic count-in\n"
            "[0:06 - 0:26] High-speed call-and-response hero verse\n"
            "[0:26 - 0:48] Soaring power-pop chorus and rapid spell-out\n"
            "[0:48 - 1:00] Explosive final shout and guitar crash\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "When there's slop, you know who to call!\n"
            "CAPYSLOP!\n"
            "From their pond, they can see it all!\n"
            "CAPYSLOP!\n"
            "When there's boredom on the attack,\n"
            "You can rest knowing they got your back!\n"
            "'Cause when the chat needs heroes on patrol,\n"
            "CAPYSLOP! GO!\n\n"
            "[Chorus]\n"
            "With their orange balanced high, they unite!\n"
            "Never met a chilly tub they couldn't fight!\n"
            "Grandpa, Pip, and Mabel shining bright,\n"
            "Pebble squeaks and Karen makes it right!\n"
            "CAPYSLOP! GO!\n\n"
            "[Verse 2]\n"
            "When there's slop, you know who to call!\n"
            "CAPYSLOP!\n"
            "From their pond, they can see it all!\n"
            "CAPYSLOP!\n"
            "Hop in voice chat, hear the battle cry,\n"
            "Melons flying high across the sky!\n\n"
            "[Outro]\n"
            "One, two, three, four!\n"
            "CAPYSLOP! LET'S GO!"
        ),
    ),
    "arthur": StudioPromptSpec(
        key="arthur",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A sunny, joyful, warm island-reggae children's educational TV theme "
            "song in C major at 114 BPM, lasting about 60 seconds. Instruments: "
            "relaxed offbeat reggae acoustic guitar skank, warm bouncy electric "
            "bass, bright steel drums and marimba, cheerful brass horns, and "
            "friendly island percussion. Vocals: a warm, smiling reggae-pop "
            "singer joined by happy children's voices shouting 'HEY!' on the beat.\n\n"
            "[0:00 - 0:06] Sunny reggae horn and guitar groove intro\n"
            "[0:06 - 0:26] Warm friendly opening verse\n"
            "[0:26 - 0:48] Uplifting sing-along 'HEY!' chorus\n"
            "[0:48 - 1:00] Joyful island horn outro and cheerful sign-off\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "Every day when you're walking down the stream,\n"
            "Every capy that you meet has an orange gleam!\n\n"
            "[Chorus]\n"
            "And I say HEY! HEY!\n"
            "What a wonderful kind of pond!\n"
            "Where we can learn to soak and play,\n"
            "And get along with each other!\n\n"
            "[Verse 2]\n"
            "You gotta listen to your Grandpa,\n"
            "Listen to the splash,\n"
            "Listen to the rhythm of the warm hot spring!\n"
            "Open up your voice chat, open up your ears,\n"
            "Pip and Mabel and Pebble are bringing all the cheers!\n"
            "It's a simple message and it comes from the pond:\n"
            "Believe in Capyslop, that's the place to start!\n\n"
            "[Chorus]\n"
            "And I say HEY! HEY!\n"
            "What a wonderful kind of pond!\n"
            "Where we can learn to soak and play,\n"
            "And get along with each other!\n\n"
            "[Outro]\n"
            "HEY! What a wonderful kind of pond! Capyslop!"
        ),
    ),
    "billnye": StudioPromptSpec(
        key="billnye",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A super-funky, high-energy 1990s kids' science TV show chant theme "
            "in F major at 134 BPM, lasting about 55 seconds. Instruments: punchy "
            "funky 90s breakbeat drums, slap bass, zany synth-brass stabs, record "
            "scratch percussion, electric guitar wah-wah riffs, and wacky cartoon "
            "lab beeps. Vocals: an enthusiastic booming TV announcer chanting "
            "'Pip the Science Pig!' with a pumped-up chanting crowd yelling "
            "'PIP! PIP! PIP! PIP!' rhythmically.\n\n"
            "[0:00 - 0:06] Funky breakbeat drum and slap-bass kick-in\n"
            "[0:06 - 0:28] High-energy name chant and rhythmic crowd yells\n"
            "[0:28 - 0:44] Fun spoken science-fact break over funky groove\n"
            "[0:44 - 0:55] Explosive final chant and zany brass hit\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "Pip the Science Pig!\n"
            "Pip the Science Pig!\n"
            "PIP! PIP! PIP! PIP! PIP! PIP!\n"
            "Pip the Science Pig!\n\n"
            "[Verse 1]\n"
            "Warm water rules!\n"
            "Pip the Science Pig!\n"
            "Buoyancy is a property of oranges!\n"
            "PIP! PIP! PIP! PIP! PIP! PIP!\n"
            "Pip the Science Pig!\n\n"
            "[Verse 2]\n"
            "Brass goggles gleaming, soggy notebook out!\n"
            "Capyslop science is what it's all about!\n"
            "Grandpa tests the steam, Mabel weighs the stones,\n"
            "Karen checks the clipboard on the hot-spring zones!\n\n"
            "[Outro]\n"
            "T-minus ten seconds to splashdown!\n"
            "PIP! PIP! PIP! PIP! PIP! PIP!\n"
            "Pip the Science Pig! Yeah!"
        ),
    ),
    "hakuna": StudioPromptSpec(
        key="hakuna",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A joyful, exuberant animated-musical African-marimba Broadway show "
            "tune in F major at 126 BPM, lasting about 65 seconds. Instruments: "
            "bright wooden marimba, lively African djembe and shaker percussion, "
            "warm bouncing upright bass, joyful orchestral woodwinds, brass "
            "swells, and cheerful handclaps. Vocals: two comedic best-friend "
            "cartoon singers — one bouncy tenor and one warm baritone — harmonizing "
            "merrily with a joyful chorus.\n\n"
            "[0:00 - 0:08] Joyful marimba and hand-drum rhythm intro\n"
            "[0:08 - 0:30] Iconic upbeat show-tune chorus\n"
            "[0:30 - 0:50] Playful buddy duet verse about pond life\n"
            "[0:50 - 1:05] Big celebratory Broadway chorus finale\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "Hakuna Capybara! Best soak of your days!\n"
            "Hakuna Capybara! Warm hot-spring craze!\n"
            "Drop all your stress in the bubbly warm stream!\n"
            "Just float with an orange and live the pond dream!\n"
            "Hakuna Capybara!\n\n"
            "[Verse 1]\n"
            "When Grandpa was a young water pig,\n"
            "He found a hot tub cozy and big!\n"
            "With a shiny sweet melon right there in his paw,\n"
            "The chillest little critter that the voice chat ever saw!\n"
            "Pip and Mabel and Pebble all sing along,\n"
            "Even Karen's tapping to our hot-spring song!\n\n"
            "[Chorus]\n"
            "Hakuna Capybara! Best soak of your days!\n"
            "Hakuna Capybara! Warm hot-spring craze!\n"
            "Zero more grumbles, just splashes and grins,\n"
            "When Capyslop joins voice chat the party begins!\n\n"
            "[Outro]\n"
            "Hakuna Capybara! Hakuna Capybara!\n"
            "Hop in voice chat — Hakuna Capybara!"
        ),
    ),
    "adventuretime": StudioPromptSpec(
        key="adventuretime",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A quirky, charming, sunny indie-ukulele cartoon TV theme song in "
            "G major at 126 BPM, lasting about 55 seconds. Instruments: bright "
            "strumming ukulele, crisp handclaps, playful toy glockenspiel, bouncy "
            "acoustic bass, light stomping drums, and cheerful kazoo accent. "
            "Vocals: a warm, slightly goofy, super-friendly indie singer joined "
            "by an exuberant gang-vocal chorus shouting the title.\n\n"
            "[0:00 - 0:06] Cheerful ukulele strum and clap-clap intro\n"
            "[0:06 - 0:26] Iconic sing-along cartoon opener\n"
            "[0:26 - 0:44] Cozy pond adventure verse with cast roll-call\n"
            "[0:44 - 0:55] Big upbeat gang-vocal finale\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "Capyslop Time, come on grab your friends!\n"
            "We'll soak to very cozy ponds!\n"
            "With Pebble the Baby and Grandpa the Elder,\n"
            "The fun will never end — it's Capyslop Time!\n\n"
            "[Verse 1]\n"
            "Pip builds a raft out of soggy brass gears,\n"
            "Mabel brings buttons and smooth souvenirs!\n"
            "Karen brings rules and a bright red pen,\n"
            "Then jumps in the bubbles and grins again!\n\n"
            "[Chorus]\n"
            "Capyslop Time, come on grab your friends!\n"
            "We'll float to very steamy lands!\n"
            "With an orange on top and a melon in hand,\n"
            "Hop right into voice chat — it's Capyslop Time!\n\n"
            "[Outro]\n"
            "The fun will never end — it's Capyslop Time! Yay!"
        ),
    ),
    "underthesea": StudioPromptSpec(
        key="underthesea",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A festive, exuberant Caribbean calypso animated-musical showstopper "
            "in C major at 138 BPM, lasting about 65 seconds. Instruments: bright "
            "ringing Trinidad steel drums, lively marimba, joyful calypso brass "
            "horns, bouncy upright bass, congas, shakers, and vibrant island "
            "percussion. Vocals: a charismatic, theatrical, upbeat Caribbean-style "
            "musical showman singing with infectious joy and a big festive chorus.\n\n"
            "[0:00 - 0:08] Sparkling steel-drum and brass calypso intro\n"
            "[0:08 - 0:30] Infectious bouncing calypso chorus\n"
            "[0:30 - 0:50] Playful rhyming verse about floating in warm water\n"
            "[0:50 - 1:05] Huge steel-drum party chorus finale\n\n"
            "Lyrics:\n"
            "[Chorus]\n"
            "Under the pond! Under the pond!\n"
            "Darling it's better down where it's warmer, take it from me!\n"
            "Up on the dry land they work all day,\n"
            "Out in the sun they type away,\n"
            "While we're devoting full time to floating under the pond!\n\n"
            "[Verse 1]\n"
            "Down here all the capys are happy,\n"
            "As off through the bubbles they glide!\n"
            "With Grandpa's big orange a-balancing,\n"
            "And Pip making waves on the side!\n"
            "Mabel's got stones on the percussion,\n"
            "Pebble squeaks right in the key,\n"
            "Even Karen drops her red clipboard,\n"
            "And dances right next to me!\n\n"
            "[Chorus]\n"
            "Under the pond! Under the pond!\n"
            "Nothing beats soaking with melons and jokes, oh can't you see!\n"
            "Hop in the voice chat and take a dip,\n"
            "Join Capyslop on a hot-spring trip,\n"
            "Right here under the pond!\n\n"
            "[Outro]\n"
            "Under the pond! Under the pond!\n"
            "Life is a party with Capyslop under the pond! Yeah!"
        ),
    ),
    "hokeypokey": StudioPromptSpec(
        key="hokeypokey",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A bouncy, classic children's circle-dance party song in G major at "
            "122 BPM, lasting about 60 seconds. Instruments: cheerful honky-tonk "
            "piano, bouncy tuba bass, bright accordion, playful clarinet, crisp "
            "snare and handclaps, and joyful brass hits. Vocals: a friendly, "
            "lively party-dance leader calling out moves with a giggling "
            "children's choir singing every chorus line together.\n\n"
            "[0:00 - 0:06] Cheerful accordion and piano dance pickup\n"
            "[0:06 - 0:46] Three playful Capy Pokey verses\n"
            "[0:46 - 1:00] Big everybody-in finale chorus and cheer\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "You put your right paw in, you take your right paw out,\n"
            "You put your right paw in and you splash it all about!\n"
            "You do the Capy Pokey and you boop your nose around,\n"
            "That's what it's all about!\n\n"
            "[Verse 2]\n"
            "You put your orange in, you take your orange out,\n"
            "You put your orange in and you balance it about!\n"
            "You do the Capy Pokey and you turn yourself around,\n"
            "That's what it's all about!\n\n"
            "[Verse 3]\n"
            "You put your whole pig in, you take your whole pig out,\n"
            "You put your whole pig in and you soak it all about!\n"
            "You do the Capy Pokey and you hop in voice right now,\n"
            "That's what it's all about!\n\n"
            "[Outro]\n"
            "Whoa, do the Capy Pokey! Whoa, do the Capy Pokey!\n"
            "Whoa, do the Capy Pokey!\n"
            "Capyslop — that's what it's all about! Hey!"
        ),
    ),
    "headshoulders": StudioPromptSpec(
        key="headshoulders",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "A super-bright, giggling preschool action sing-along song in C major "
            "starting at 120 BPM and playfully accelerating through each verse "
            "up to a silly fast tempo, lasting about 58 seconds. Instruments: "
            "bouncy glockenspiel, cheerful acoustic guitar, bright upright piano, "
            "snare march, tuba bass, and comic slide-whistle accents. Vocals: an "
            "enthusiastic kids'-show singer and excited children's chorus clearly "
            "singing each body-part line faster and faster.\n\n"
            "[0:00 - 0:06] Bright glockenspiel and piano pickup\n"
            "[0:06 - 0:24] Medium-tempo clear first verse\n"
            "[0:24 - 0:42] Faster second verse with giggles\n"
            "[0:42 - 0:58] Super-fast silly finale verse and cheer\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "Orange, whiskers, paws and toes, paws and toes!\n"
            "Orange, whiskers, paws and toes, paws and toes!\n"
            "And round little ears and a boopable nose,\n"
            "Orange, whiskers, paws and toes, paws and toes!\n\n"
            "[Verse 2]\n"
            "Faster now! Ready?\n"
            "Orange, whiskers, paws and toes, paws and toes!\n"
            "Orange, whiskers, paws and toes, paws and toes!\n"
            "Grandpa, Pip, Mabel, Pebble, Karen go,\n"
            "Orange, whiskers, paws and toes, paws and toes!\n\n"
            "[Outro]\n"
            "Super fast! Here we go!\n"
            "Orange, whiskers, paws and toes, paws and toes!\n"
            "Orange, whiskers, paws and toes, paws and toes!\n"
            "Hop in voice chat, boop that nose,\n"
            "Capyslop from head to toes! Hooray!"
        ),
    ),
    "spider": StudioPromptSpec(
        key="spider",
        model=DEFAULT_LYRIA_MODEL,
        prompt=(
            "An adorable, warm, bouncy nursery-rhyme sing-along song in G major "
            "at 110 BPM, lasting about 60 seconds. Instruments: playful pizzicato "
            "strings, bright glockenspiel, warm strumming ukulele, gentle acoustic "
            "guitar, upright bass, soft raindrop marimba accents, and light "
            "brushed drums. Vocals: a sweet, expressive storybook singer joined "
            "by a cheerful children's chorus.\n\n"
            "[0:00 - 0:06] Cute glockenspiel and ukulele pickup\n"
            "[0:06 - 0:30] Classic nursery-rhyme verse about little Pebble\n"
            "[0:30 - 0:50] Playful second verse with the whole Capyslop crew\n"
            "[0:50 - 1:00] Happy sing-along finale and splash chime\n\n"
            "Lyrics:\n"
            "[Verse 1]\n"
            "The itsy bitsy Pebble wobbled up the warm pond spout,\n"
            "Eep, eep!\n"
            "Down came the bubbles and splashed little Pebble out!\n"
            "Out came the orange and warmed up all the rain,\n"
            "And the itsy bitsy Pebble wobbled up the spout again!\n\n"
            "[Verse 2]\n"
            "The cozy little Grandpa climbed into the hot spring tub,\n"
            "Pip brought a wrench and gave the leaky pipe a rub!\n"
            "Mabel brought a button and Karen checked the heat,\n"
            "And all the Capyslop friends made the bubbly pond complete!\n\n"
            "[Outro]\n"
            "The itsy bitsy Pebble wobbled up the warm pond spout,\n"
            "Hop in voice chat, hear us splash and shout!\n"
            "Out came the orange and warmed up all the rain,\n"
            "And Pebble and Capyslop splashed in the pond again! Eep!"
        ),
    ),
}


def check_prompt_ip_clean(prompt: str) -> list[str]:
    """Return any forbidden copyrighted brand/character terms found in ``prompt``."""
    lowered = prompt.casefold()
    return [
        term
        for term in FORBIDDEN_PROMPT_TERMS
        if re.search(rf"\b{re.escape(term)}\b", lowered)
    ]


def load_paid_api_keys(
    *,
    keys: Sequence[str] | None = None,
    key_file: Path | None = None,
) -> tuple[str, ...]:
    """Load Paid Tier 1 Gemini API keys (never logging or exposing raw values).

    Resolution order:
    1. Explicit ``keys`` sequence
    2. ``GEMINI_PAID_API_KEYS`` env var (comma or newline separated)
    3. ``key_file`` or ``GEMINI_PAID_API_KEY_FILE`` (default
       ``~/.config/discord-bot/gemini-paid-keys``, one key per line)
    4. Fallback ``GEMINI_API_KEY`` env var
    """
    raw_items: list[str] = []
    if keys:
        raw_items.extend(keys)
    else:
        env_multi = os.environ.get("GEMINI_PAID_API_KEYS", "").strip()
        if env_multi:
            raw_items.extend(re.split(r"[\s,]+", env_multi))
        else:
            path = (
                key_file
                if key_file is not None
                else Path(
                    os.environ.get("GEMINI_PAID_API_KEY_FILE", DEFAULT_PAID_KEY_FILE)
                ).expanduser()
            )
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    cleaned = line.split("#", 1)[0].strip()
                    if cleaned:
                        raw_items.append(cleaned)
            if not raw_items:
                fallback = os.environ.get("GEMINI_API_KEY", "").strip()
                if fallback:
                    raw_items.append(fallback)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        trimmed = item.strip()
        if trimmed and trimmed not in seen:
            seen.add(trimmed)
            deduped.append(trimmed)
    return tuple(deduped)


class PaidKeyPool:
    """Round-robin Paid Tier 1 API key pool with 429 cooldown & Free-tier trip."""

    def __init__(
        self,
        keys: Sequence[str],
        *,
        default_cooldown: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._keys: tuple[str, ...] = tuple(k.strip() for k in keys if k.strip())
        self._default_cooldown = max(1.0, float(default_cooldown))
        self._clock: Callable[[], float] = clock or time.monotonic
        self._cooldown_until: dict[int, float] = {}
        self._disabled: dict[int, str] = {}
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._keys)

    def acquire(self) -> tuple[int, str]:
        """Return ``(key_index, key)`` for the next healthy key, or raise."""
        if not self._keys:
            msg = (
                "No Paid Tier 1 Google API keys configured. Set GEMINI_PAID_API_KEYS "
                f"or create {DEFAULT_PAID_KEY_FILE} (one key per line)."
            )
            raise PaidKeyExhaustedError(msg)
        now = self._clock()
        n = len(self._keys)
        soonest_wait: float | None = None
        for offset in range(n):
            idx = (self._cursor + offset) % n
            if idx in self._disabled:
                continue
            until = self._cooldown_until.get(idx, 0.0)
            if until <= now:
                self._cooldown_until.pop(idx, None)
                self._cursor = (idx + 1) % n
                return idx, self._keys[idx]
            wait = until - now
            soonest_wait = wait if soonest_wait is None else min(soonest_wait, wait)

        if soonest_wait is not None:
            msg = (
                f"All {n} Paid Tier 1 API key(s) are cooling down "
                f"(next available in {soonest_wait:.0f}s)"
            )
            raise PaidKeyExhaustedError(msg)
        reasons = "; ".join(
            f"key#{i + 1}: {reason}" for i, reason in sorted(self._disabled.items())
        )
        msg = f"All {n} configured API key(s) rejected for Lyria ({reasons})"
        raise PaidKeyExhaustedError(msg)

    def mark_rate_limited(self, idx: int, *, retry_after: float | None = None) -> float:
        duration = (
            self._default_cooldown
            if retry_after is None
            else max(1.0, float(retry_after))
        )
        self._cooldown_until[idx] = self._clock() + duration
        return duration

    def mark_disabled(self, idx: int, reason: str) -> None:
        self._disabled[idx] = reason


def parse_interactions_audio(data: dict[str, Any]) -> tuple[bytes, str, str, str]:
    """Extract ``(audio_bytes, mime_type, lyrics_text, interaction_id)`` from JSON."""
    interaction_id = str(data.get("id") or "")
    lyrics_parts: list[str] = []
    audio_b64 = ""
    mime_type = "audio/mpeg"

    steps = data.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            if step.get("type") not in (None, "model_output"):
                continue
            content = step.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "audio" and isinstance(block.get("data"), str):
                    audio_b64 = block["data"]
                    if isinstance(block.get("mime_type"), str) and block["mime_type"]:
                        mime_type = block["mime_type"]
                elif btype == "text" and isinstance(block.get("text"), str):
                    text = block["text"].strip()
                    if text:
                        lyrics_parts.append(text)

    # Compatibility fallback for older `outputs` shape
    outputs = data.get("outputs")
    if not audio_b64 and isinstance(outputs, list):
        for block in outputs:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "audio" and isinstance(block.get("data"), str):
                audio_b64 = block["data"]
                if isinstance(block.get("mime_type"), str) and block["mime_type"]:
                    mime_type = block["mime_type"]
            elif btype == "text" and isinstance(block.get("text"), str):
                text = block["text"].strip()
                if text:
                    lyrics_parts.append(text)

    if not audio_b64:
        msg = f"Interactions response {interaction_id or '(no id)'} contained no audio"
        raise ParodyStudioError(msg)
    try:
        audio_bytes = base64.b64decode(audio_b64, validate=True)
    except ValueError as exc:
        msg = "Interactions response returned invalid base64 audio"
        raise ParodyStudioError(msg) from exc
    if not audio_bytes:
        msg = "Interactions response returned empty audio payload"
        raise ParodyStudioError(msg)
    return audio_bytes, mime_type, "\n\n".join(lyrics_parts).strip(), interaction_id


async def generate_lyria_track(
    prompt: str,
    pool: PaidKeyPool,
    *,
    model: str = DEFAULT_LYRIA_MODEL,
    interactions_url: str = INTERACTIONS_URL,
    timeout: float = LYRIA_TIMEOUT_SEC,
    session: aiohttp.ClientSession | None = None,
) -> GeneratedLyriaAudio:
    """Call the Lyria Interactions API with automatic multi-key failover."""
    flagged = check_prompt_ip_clean(prompt)
    if flagged:
        msg = (
            f"Refusing Lyria prompt containing copyrighted terms: {', '.join(flagged)}"
        )
        raise ParodyStudioError(msg)

    payload: dict[str, Any] = {"model": model, "input": prompt}
    owns_session = session is None
    client = (
        session
        if session is not None
        else aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout))
    )
    attempts = max(1, len(pool))
    last_error: Exception | None = None
    try:
        for _ in range(attempts):
            idx, api_key = pool.acquire()
            headers = {
                "Content-Type": "application/json",
                "Api-Revision": API_REVISION,
                "x-goog-api-key": api_key,
            }
            try:
                async with client.post(
                    interactions_url,
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as resp:
                    if resp.status == HTTPStatus.TOO_MANY_REQUESTS:
                        body = await resp.text()
                        if "free tier" in body.casefold():
                            pool.mark_disabled(idx, "Free Tier key (requires Paid)")
                            last_error = PaidKeyExhaustedError(
                                f"Key #{idx + 1} is Free Tier; "
                                "Lyria requires Paid Tier 1"
                            )
                            continue
                        retry_after = parse_retry_after(
                            resp.headers.get("Retry-After"), body
                        )
                        cooldown = pool.mark_rate_limited(idx, retry_after=retry_after)
                        log.warning(
                            "Lyria HTTP 429 on key #%d; cooling down %.0fs",
                            idx + 1,
                            cooldown,
                        )
                        last_error = PaidKeyExhaustedError(
                            f"Lyria HTTP 429 on key #{idx + 1}: {body[:200]}"
                        )
                        continue
                    if resp.status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
                        body = (await resp.text())[:200]
                        pool.mark_disabled(idx, f"HTTP {resp.status}")
                        last_error = ParodyStudioError(
                            f"Lyria auth HTTP {resp.status} on key #{idx + 1}: {body}"
                        )
                        continue
                    if resp.status != HTTPStatus.OK:
                        body = (await resp.text())[:280]
                        msg = f"Lyria HTTP {resp.status} for {model}: {body}"
                        raise ParodyStudioError(msg)
                    data: Any = await resp.json()
            except (ParodyStudioError, PaidKeyExhaustedError):
                raise
            except (aiohttp.ClientError, TimeoutError, ValueError, OSError) as exc:
                msg = f"Lyria request failed for {model}: {exc!r}"
                raise ParodyStudioError(msg) from exc

            if not isinstance(data, dict):
                msg = f"Lyria returned non-object JSON payload for {model}"
                raise ParodyStudioError(msg)
            audio_bytes, mime_type, lyrics, interaction_id = parse_interactions_audio(
                data
            )
            return GeneratedLyriaAudio(
                audio_bytes=audio_bytes,
                mime_type=mime_type,
                returned_lyrics=lyrics,
                interaction_id=interaction_id,
                model=model,
                key_index=idx,
            )
        if last_error is not None:
            raise last_error
        raise PaidKeyExhaustedError("No Paid Tier 1 key succeeded for Lyria request")
    finally:
        if owns_session:
            await client.close()


def _parse_loudnorm_json(stderr: str) -> dict[str, str]:
    matches = list(re.finditer(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.DOTALL))
    if not matches:
        msg = "ffmpeg loudnorm pass 1 did not emit loudness JSON"
        raise ParodyStudioError(msg)
    raw = json.loads(matches[-1].group(0))
    return {str(k): str(v) for k, v in raw.items()}


def master_audio_to_studio_ogg(
    raw_audio: bytes,
    out_path: Path,
    *,
    input_ext: str = ".mp3",
    ffmpeg: str = "ffmpeg",
    target_lufs: float = MASTER_TARGET_LUFS,
    true_peak_db: float = MASTER_TRUE_PEAK_DB,
    lra: float = MASTER_LRA,
) -> Path:
    """Two-pass BS.1770-4 master raw audio to 48 kHz stereo Ogg/Opus atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="capy-parody-master-") as tmpdir:
        src = Path(tmpdir) / f"raw{input_ext}"
        src.write_bytes(raw_audio)

        # Pass 1: measure true integrated loudness, true peak, LRA, and threshold
        pass1 = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-i",
                str(src),
                "-af",
                (
                    f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}"
                    ":print_format=json"
                ),
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if pass1.returncode != 0:
            msg = f"ffmpeg loudnorm pass 1 failed: {pass1.stderr[-300:]}"
            raise ParodyStudioError(msg)
        stats = _parse_loudnorm_json(pass1.stderr)

        # Pass 2: linear loudness normalize, 48 kHz soxr resample, Opus encode
        af = (
            f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}"
            f":measured_I={stats['input_i']}"
            f":measured_LRA={stats['input_lra']}"
            f":measured_TP={stats['input_tp']}"
            f":measured_thresh={stats['input_thresh']}"
            f":offset={stats['target_offset']}"
            ":linear=true:print_format=summary,"
            "aresample=48000:resampler=soxr,"
            "afade=t=in:st=0:d=0.015"
        )
        tmp_out = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
        try:
            pass2 = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(src),
                    "-af",
                    af,
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    "-c:a",
                    "libopus",
                    "-vbr",
                    "on",
                    "-application",
                    "audio",
                    "-b:a",
                    MASTER_OPUS_BITRATE,
                    "-f",
                    "ogg",
                    str(tmp_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if pass2.returncode != 0 or not tmp_out.is_file():
                msg = f"ffmpeg loudnorm pass 2 failed: {pass2.stderr[-300:]}"
                raise ParodyStudioError(msg)
            os.replace(tmp_out, out_path)
        finally:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)
    return out_path


def verify_studio_ogg(
    path: Path,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    min_duration_sec: float = 10.0,
    max_duration_sec: float = 180.0,
) -> StudioAudioMetrics:
    """Run external ffprobe + ffmpeg ebur128 acoustic oracle on a studio OGG."""
    raw = path.read_bytes()
    if not raw.startswith(b"OggS"):
        msg = f"{path} is not a valid Ogg container (missing OggS header)"
        raise ParodyStudioError(msg)

    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "format=duration,bit_rate,size:stream=codec_name,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    stream = info["streams"][0]
    fmt = info["format"]
    codec = str(stream["codec_name"])
    sample_rate = int(stream["sample_rate"])
    channels = int(stream["channels"])
    duration = float(fmt["duration"])
    bit_rate = int(fmt.get("bit_rate") or 0)
    size_bytes = int(fmt.get("size") or len(raw))

    if codec != "opus" or sample_rate != 48000 or channels != 2:
        msg = (
            f"{path} stream mismatch: got {codec} {sample_rate}Hz {channels}ch, "
            "expected opus 48000Hz 2ch"
        )
        raise ParodyStudioError(msg)
    if not (min_duration_sec <= duration <= max_duration_sec):
        msg = (
            f"{path} duration {duration:.2f}s outside expected range "
            f"[{min_duration_sec:.1f}s, {max_duration_sec:.1f}s]"
        )
        raise ParodyStudioError(msg)

    ebur = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(path),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lufs_matches = re.findall(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS", ebur.stderr)
    tp_matches = re.findall(r"Peak:\s+(-?\d+(?:\.\d+)?)\s+dBFS", ebur.stderr)
    if not lufs_matches or not tp_matches:
        msg = f"ffmpeg ebur128 failed to report loudness/peak for {path}"
        raise ParodyStudioError(msg)
    lufs = float(lufs_matches[-1])
    true_peak = float(tp_matches[-1])

    if not (-15.5 <= lufs <= -12.5):
        msg = f"{path} loudness {lufs:.2f} LUFS out of target range [-15.5, -12.5]"
        raise ParodyStudioError(msg)
    if true_peak > -1.0:
        msg = f"{path} true peak {true_peak:.2f} dBFS exceeds -1.0 dBFS ceiling"
        raise ParodyStudioError(msg)

    return StudioAudioMetrics(
        codec_name=codec,
        sample_rate=sample_rate,
        channels=channels,
        duration_sec=duration,
        bit_rate=bit_rate,
        integrated_lufs=lufs,
        true_peak_db=true_peak,
        size_bytes=size_bytes,
    )


async def generate_and_install_song(
    song_key: str,
    pool: PaidKeyPool,
    *,
    audio_dir: Path | None = None,
    model_override: str | None = None,
    interactions_url: str = INTERACTIONS_URL,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    session: aiohttp.ClientSession | None = None,
) -> tuple[Path, GeneratedLyriaAudio, StudioAudioMetrics]:
    """Generate one studio parody via Lyria, master to -14 LUFS OGG, and verify."""
    if song_key not in STUDIO_PROMPTS:
        known = ", ".join(sorted(STUDIO_PROMPTS))
        msg = f"No studio prompt defined for {song_key!r} (available: {known})"
        raise ParodyStudioError(msg)
    if song_key not in PARODY_BY_KEY:
        msg = f"Song key {song_key!r} is not registered in friendbot.parody"
        raise ParodyStudioError(msg)

    spec = STUDIO_PROMPTS[song_key]
    model = model_override or spec.model
    generated = await generate_lyria_track(
        spec.prompt,
        pool,
        model=model,
        interactions_url=interactions_url,
        session=session,
    )
    ext = ".wav" if "wav" in generated.mime_type.casefold() else ".mp3"
    out_dir = audio_dir if audio_dir is not None else parody_audio_dir()
    out_path = out_dir / f"{song_key}.ogg"
    await asyncio.to_thread(
        master_audio_to_studio_ogg,
        generated.audio_bytes,
        out_path,
        input_ext=ext,
        ffmpeg=ffmpeg,
    )
    metrics = await asyncio.to_thread(
        verify_studio_ogg,
        out_path,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        min_duration_sec=spec.min_duration_sec,
        max_duration_sec=spec.max_duration_sec,
    )
    if generated.returned_lyrics:
        lyrics_sidecar = out_dir / f"{song_key}.lyrics.txt"
        lyrics_sidecar.write_text(generated.returned_lyrics + "\n", encoding="utf-8")
    return out_path, generated, metrics
