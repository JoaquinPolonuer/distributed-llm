"""Find a reusable chat header without sampling or storing any user's prompt."""
from os.path import commonprefix


def public_chat_prefix(encode_chat):
    """Use the serving tokenizer, including its system message and chat flags.

    A token straddling the header and a user's first character might differ.
    Pipeline also checks every ID against the actual input before reuse.
    """
    probes = [list(encode_chat([{"role": "user", "content": text}]))
              for text in ("A", "Z", "4", "Hola")]
    prefix = commonprefix(probes)
    if not prefix or any(len(row) == len(prefix) for row in probes):
        return ()
    return tuple(prefix)
