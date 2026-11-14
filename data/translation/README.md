# Translation data (FLORES-200)

`TranslationDatasetFactory` (see `datasets.py`) expects the official
FLORES-200 release layout, unpacked here:

```
data/translation/
  flores200_dataset/
    dev/
      eng_Latn.dev
      fra_Latn.dev
      deu_Latn.dev
      ...
    devtest/
      eng_Latn.devtest
      fra_Latn.devtest
      deu_Latn.devtest
      ...
```

Each `{lang_code}.{split}` file is plain text, one sentence per line, and
the same line number refers to the same underlying sentence across every
language file (FLORES is a fully parallel corpus) -- that alignment is what
lets us build pos/neg pairs ("sentence in target language" vs. "same
sentence in English") without any extra annotation.

## How to get the data

FLORES-200 is a gated dataset on Hugging Face (`facebook/flores`) and its
open successor `openlanguagedata/flores_plus` is gated too -- both require
logging into a HF account and accepting the dataset's terms on its page
before a token can download it. Easiest path is Meta's direct download,
which has no such gate:

1. Download `flores200_dataset.tar.gz` from the FLORES-200 repo
   (https://github.com/facebookresearch/flores/tree/main/flores200) --
   follow the "dataset" link there for the current download URL.
2. Extract it here:
   ```
   tar -xzf flores200_dataset.tar.gz -C data/translation/
   ```
   This produces the `flores200_dataset/{dev,devtest}/` layout above.

Language codes are FLORES-200's `{lang}_{script}` codes, e.g. `eng_Latn`
(English), `fra_Latn` (French), `deu_Latn` (German), `spa_Latn` (Spanish),
`cmn_Hans` (Mandarin, simplified), `jpn_Jpan` (Japanese).
