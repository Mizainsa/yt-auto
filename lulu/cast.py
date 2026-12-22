"""Lulu's Little Mischief (@LuluLittleMischief): the English 3D-cartoon Shorts channel. A separate project from
every other channel in this repository: its own cast, series, engine (lulu/), workflow (lulu-short.yml), output
branch (lulu-out) and Google account. Nothing here is shared with the other channels' ideas or files.

This file holds the fixed look and voice of every character and the series list.
"""

STYLE = ("3D animated movie still, Pixar-style high quality CGI render, soft global illumination, warm cozy colors, "
         "rich detail, shallow depth of field, vertical frame, ")

# The same words every time, so every picture draws the same people.
LOOKS = {
    "LULU": ("Lulu, a cute chubby 3-year-old toddler girl with big round brown eyes, curly light-brown hair in two "
             "puffy pigtails with yellow bows, wearing a mint green romper"),
    "MAX": ("Max, an 8-year-old boy with messy dark-brown hair and freckles, wearing a red hoodie and blue jeans"),
    "MOM": ("Mom, a young mother with a brown hair bun, warm brown eyes and a cream knit sweater"),
    "DAD": ("Dad, a young father with short black hair, a short trimmed beard and round glasses, wearing a navy "
            "t-shirt"),
    "GRANDMA": ("Grandma, a sweet grandmother with short silver curly hair, round glasses and a lavender cardigan"),
    "BISCUIT": ("Biscuit, a fluffy golden retriever puppy with a red collar"),
}

# Gemini prebuilt voices. Every character but the puppy talks.
VOICES = {
    "lulu": ("Leda", "Say this as a cute 3-year-old toddler girl: a small, high, playful little voice with toddler "
                     "pronunciation, very expressive:"),
    "max": ("Puck", "Say this as an excited 8-year-old American boy, natural and expressive:"),
    "mom": ("Kore", "Say this as a warm young American mom in her thirties, natural and expressive for the moment:"),
    "dad": ("Achird", "Say this as a friendly young American dad in his thirties, a little overwhelmed, natural and "
                      "expressive:"),
    "grandma": ("Gacrux", "Say this as a sweet American grandmother in her seventies, gentle, warm and amused:"),
    "narrator": ("Sulafat", "Say this as a warm, playful storyteller narrating a family cartoon, with a smile in the "
                            "voice:"),
}
# when a voice name is refused, the nearest of the long-standing ones
VOICE_FALLBACK = {"Achird": "Charon", "Gacrux": "Kore", "Sulafat": "Charon"}

CAPTION_COLOURS = {"lulu": "&H00B67EFF", "max": "&H00FFB54D", "mom": "&H0066E0FF", "dad": "&H0080FF80",
                   "grandma": "&H00FFB0E0", "narrator": "&H00FFFFFF"}      # ASS colours (&HAABBGGRR)

SERIES = [
    {"key": "mischief", "name": "Lulu's Mischief",
     "about": "Lulu, alone for one minute, turns an ordinary home moment into a big innocent mess (makeup, flour, "
              "toilet paper, crayons on the wall, the laundry basket...). Mom or Dad finds it, and Lulu's sweet "
              "reply wins them over."},
    {"key": "vs_max", "name": "Lulu vs Max",
     "about": "Big brother Max (8) against little sister Lulu (3): snacks, toys, the TV remote, the front seat. Max "
              "plans, Lulu outsmarts him without trying, and the grown-ups always believe Lulu."},
    {"key": "dad_alone", "name": "Dad Alone with Lulu",
     "about": "Mom steps out and Dad is in charge: hair bows, bath time, dinner, bedtime. Dad is confident, Lulu has "
              "other plans, and Mom comes back to a surprise."},
    {"key": "biscuit", "name": "Lulu & Biscuit",
     "about": "Lulu and her puppy Biscuit are a team of tiny troublemakers: shared snacks, muddy paws, a stolen "
              "sock, hide and seek. Biscuit never talks; he reacts."},
    {"key": "grandma", "name": "At Grandma's",
     "about": "A visit to Grandma's house: Grandma spoils Lulu, breaks every rule Mom set, and the two of them hide "
              "it together until the funny reveal."},
    {"key": "first_time", "name": "Lulu's First Time",
     "about": "Lulu tries something for the first time (lemon, snow, the vacuum cleaner, a haircut, the dentist "
              "chair, a big slide) and reacts in the funniest, sweetest way."},
]
