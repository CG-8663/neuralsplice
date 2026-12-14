import sys

import numpy as np
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
msgs = [
    {"role": "user", "content": "Explain in three sentences why the sky looks blue during the day and red at sunset."}
]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
ids = ids if isinstance(ids, list) else ids["input_ids"]
np.asarray(ids, dtype=np.uint32).tofile(sys.argv[2])
print(len(ids))
