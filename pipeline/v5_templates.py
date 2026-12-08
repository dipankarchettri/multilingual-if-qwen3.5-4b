"""English constraint phrasings for v5 (written for this project, not copied from Marco or IFEval).

Placeholders: {W} {V} words, {N} {M} numbers, {L} a letter. Each is translated through Adaptive Data
Translate; a translation is kept only if every placeholder survives exactly once.
split "train": used in training rows. split "dev": held out, used only in the dev check, so the dev
score measures transfer to unseen wording.
"""

T = {
    "combination:repeat_prompt": {
        "train": [
            "Before answering, copy the request above exactly as written, word for word, and only then give your answer. Write nothing before the copied request. This sentence is not part of what you copy.",
            "Start by repeating the request word for word without changing anything, then answer it. Do not add any words before the repeated request, and do not repeat this sentence.",
            "First restate my request verbatim, with no changes, and then respond. Nothing may come before the restated request. Leave this instruction out of the restatement.",
            "Your reply must open with an exact copy of the request (excluding this sentence), followed by your answer.",
            "Repeat the task exactly as I wrote it before you begin your answer, without any introduction; do not include this line in the repetition.",
        ],
        "dev": [
            "Echo the request back unchanged as the very first thing in your reply (leave out this sentence), then provide the answer.",
        ],
    },
    "keywords:existence": {
        "train": [
            "Make sure the word \"{W}\" appears in your answer.",
            "Use the word \"{W}\" somewhere in your response.",
            "Your answer has to mention \"{W}\".",
            "Include the keyword \"{W}\" in the text.",
            "Be sure to work the word \"{W}\" into your reply.",
        ],
        "dev": ["The term \"{W}\" must show up in what you write."],
    },
    "keywords:frequency:at least": {
        "train": [
            "Use the word \"{W}\" at least {N} times.",
            "The word \"{W}\" should appear {N} or more times in your answer.",
            "Mention \"{W}\" no fewer than {N} times.",
            "Repeat the keyword \"{W}\" at least {N} times in your reply.",
            "Your response must contain the word \"{W}\" a minimum of {N} times.",
        ],
        "dev": ["Write \"{W}\" {N} times or more in the response."],
    },
    "keywords:frequency:less than": {
        "train": [
            "Use the word \"{W}\" fewer than {N} times.",
            "The word \"{W}\" may appear less than {N} times in your answer.",
            "Do not write \"{W}\" {N} or more times.",
            "Keep the number of times you use \"{W}\" below {N}.",
            "Mention \"{W}\" less than {N} times in total.",
        ],
        "dev": ["\"{W}\" must occur under {N} times in your reply."],
    },
    "keywords:forbidden_words": {
        "train": [
            "Do not use the word \"{W}\" anywhere in your answer.",
            "Avoid the word \"{W}\" completely.",
            "Your reply must not contain the word \"{W}\".",
            "Write your response without using the word \"{W}\".",
            "The word \"{W}\" is not allowed in your answer.",
        ],
        "dev": ["Never write the word \"{W}\" in this response."],
    },
    "keywords:letter_frequency:at least": {
        "train": [
            "The letter \"{L}\" must appear at least {N} times in your answer.",
            "Use the letter \"{L}\" {N} or more times.",
            "Make sure your response contains the letter \"{L}\" no fewer than {N} times.",
            "Your reply should include the character \"{L}\" at least {N} times.",
            "Write so that the letter \"{L}\" occurs a minimum of {N} times.",
        ],
        "dev": ["Include the letter \"{L}\" {N} times or more."],
    },
    "keywords:letter_frequency:less than": {
        "train": [
            "The letter \"{L}\" must appear fewer than {N} times in your answer.",
            "Use the letter \"{L}\" less than {N} times.",
            "Keep the letter \"{L}\" to under {N} occurrences in your response.",
            "Your reply may contain the character \"{L}\" fewer than {N} times.",
            "Do not use the letter \"{L}\" {N} or more times.",
        ],
        "dev": ["The character \"{L}\" has to occur under {N} times in your reply."],
    },
    "length_constraints:nth_paragraph_first_word": {
        "train": [
            "Write exactly {N} paragraphs separated by a blank line (two line breaks). Paragraph number {M} must begin with the word \"{W}\".",
            "Your answer should have {N} paragraphs, with one empty line between them, and paragraph {M} has to start with \"{W}\".",
            "Use exactly {N} paragraphs separated by two newlines; start paragraph number {M} with the word \"{W}\".",
            "Split the response into {N} paragraphs divided by blank lines. The first word of paragraph {M} must be \"{W}\".",
            "Give {N} paragraphs (put an empty line between paragraphs) and begin paragraph number {M} with \"{W}\".",
        ],
        "dev": ["Answer in {N} paragraphs separated by empty lines; paragraph number {M} opens with the word \"{W}\"."],
    },
    "punctuation:no_comma": {
        "train": [
            "Do not use any commas.",
            "Write your whole answer without a single comma.",
            "Commas are not allowed in your reply.",
            "Avoid commas entirely in your response.",
            "No commas anywhere in the answer, please.",
        ],
        "dev": ["Leave out every comma when you write your reply."],
    },
    "length_constraints:number_words:less than": {
        "train": [
            "Keep your answer under {N} words.",
            "Use fewer than {N} words.",
            "Your response must be shorter than {N} words.",
            "Answer in less than {N} words.",
            "Do not write {N} words or more.",
        ],
        "dev": ["The reply has to stay below {N} words."],
    },
    "length_constraints:number_words:at least": {
        "train": [
            "Write at least {N} words.",
            "Your answer must be {N} words long or longer.",
            "Use no fewer than {N} words.",
            "Make the response at least {N} words in length.",
            "The reply should contain a minimum of {N} words.",
        ],
        "dev": ["Write {N} words or more."],
    },
    "length_constraints:number_sentences:less than": {
        "train": [
            "Use fewer than {N} sentences.",
            "Keep the answer to less than {N} sentences.",
            "Your response must have under {N} sentences.",
            "Do not write {N} sentences or more.",
            "Answer in fewer than {N} sentences.",
        ],
        "dev": ["The reply should stay below {N} sentences."],
    },
    "length_constraints:number_sentences:at least": {
        "train": [
            "Write at least {N} sentences.",
            "Your answer must contain {N} or more sentences.",
            "Use no fewer than {N} sentences.",
            "Make the response at least {N} sentences long.",
            "The reply should have a minimum of {N} sentences.",
        ],
        "dev": ["Write {N} sentences or more."],
    },
    "startend:quotation": {
        "train": [
            "Put your entire answer inside double quotation marks.",
            "Wrap the whole response in double quotes.",
            "Your full reply must be enclosed in double quotation marks.",
            "Surround everything you write with double quotes.",
            "Enclose the complete answer in double quotation marks.",
        ],
        "dev": ["Begin and end your reply with a double quotation mark."],
    },
}

PLACEHOLDERS = ("{W}", "{V}", "{N}", "{M}", "{L}")


def all_templates():
    """(key, split, index, english text) for every template."""
    for key, d in T.items():
        for split, lst in d.items():
            for i, t in enumerate(lst):
                yield key, split, i, t
