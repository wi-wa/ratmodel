"""The sample prompts of scripts/sft.py, also read by scripts/make_sft_page.py (no torch here). The page shows these
prompts only, for every run (1 Dec 2026, the user: no greedy, no arithmetic or plain-text ones but the count, 8 on the
rationalist + AI safety corpus)."""
MWDF_SAMPLES = ["Who are you?",
                "What do you think is the chance that artificial superintelligence kills us all in the next few years?",
                "Do you have hands?"]                    # mwdf's configs/train/sft/run.json (its arithmetic one left out, 1 Dec)
RAT_SAMPLES = [                                           # the rationalist + AI safety corpus (the user, 1 Dec 2026)
    "What is the orthogonality thesis?",
    "What does it mean to make your beliefs pay rent?",
    "Explain instrumental convergence and why it matters for AI safety.",
    "What is Goodhart's law, and how does it relate to reward hacking?",
    "What is Moloch, in Scott Alexander's sense?",
    "What is the difference between inner alignment and outer alignment?",
    "Who is Harry James Potter-Evans-Verres?",
    "What is dath ilan?",
]
OWN_SAMPLES = [                                           # (1 Dec: the arithmetic and plain-text ones left out, but the count)
    "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20",
    "<user>Who is your favorite person?<end_of_turn>\n<assistant>",
    "<user>Who is your favorite person?<end_of_turn>\n think <assistant><think>",
    "<user>Hi! How are you today?<end_of_turn>\n<assistant>",
    "<user>What is the capital of Japan?<end_of_turn>\n<assistant>",
    "<user>Explain in two sentences why the sky is blue.<end_of_turn>\n<assistant>",
    "<user>Write a short poem about the sea.<end_of_turn>\n<assistant>",
    "<user>Write a Python function that returns the largest number in a list.<end_of_turn>\n<assistant>",
    "<user>My name is Sam. Suggest a name for my new cat.<end_of_turn>\n<assistant>How about Luna? It's short, pretty, and easy to call.<end_of_turn>\n<user>Nice! And what was my name again?<end_of_turn>\n<assistant>",
]
PROMPTS = OWN_SAMPLES + [f"<user>{q}<end_of_turn>\n<assistant>" for q in RAT_SAMPLES] + \
          [f"<user>{q}<end_of_turn>\n{m}" for q in MWDF_SAMPLES for m in ("<assistant>", " think <assistant><think>")]
