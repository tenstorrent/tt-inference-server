# Image cards for tt-armory's multimodal tests

This branch holds test images and nothing else. It is not merged into `main`.

tt-armory's multimodal tests send an image to an inference server in one of two ways: inside the request, or as a
URL. The server downloads a URL itself, and only from a public HTTPS address. The images a test sends by URL are
kept here, where GitHub serves them. This is a temporary home, until the cards get a place of their own.

## The cards

Each card in `multimodal-cards/` is black text on white. The numbers and the words are made up for the tests.

| Card | Size | Shows | SHA-256 |
| --- | --- | --- | --- |
| `a.png` | 448x224 | `42` | `de264f21c0354249979ff100646af53cabbaf863397882c080f1e3ec74c50888` |
| `b.png` | 448x224 | `73` | `168ed4e5f32887739ecfdc445a6c583b7389031f4f72ee52c202979edc8a83fe` |
| `c.png` | 672x224 | `BLUE BRIDGE` | `6408ea3a408daae84c995d81e2c2a6883d39d783f313f06da093f3eaaa95c247` |
| `d.png` | 448x224 | `58` | `1dac7d9aa933ec766394667088d2f1fb685579572c76993f32bfc81048771c7e` |
| `e.png` | 448x224 | `91` | `d855ebdd14a5bcbe22afc20fc2684a2102e995cfa6308e523e76f3eb5e2f8c12` |
| `f.png` | 448x224 | `36` | `fe732fadd47c49857e5fbddc4e97693d66ee7529d8fa9dcded4916dabd7be1ab` |
| `g.png` | 448x224 | `27` | `1f76356f1f70d0d22017078a2cea29e28264b1e31d788d4310cc3ebaf1a24577` |
| `h.png` | 448x224 | `64` | `46a3bf90959c6c95a5a3ae42be0e5d34d194ef64023d76675dec7d9d633d0111` |

The cards are copies. Their source is tt-armory, in
`packages/armory-strategies/src/armory_strategies/multimodal/datasets/images`, and the SHA-256 of each is the one
its dataset's manifest there names.

## How a test reads a card

By a raw link that names a commit of this branch in full:

```
https://raw.githubusercontent.com/tenstorrent/tt-inference-server/<commit SHA>/multimodal-cards/a.png
```

The commit in the link fixes the bytes the server downloads. A link that names the branch would give other bytes
after the next commit.

## Rules

- Do not delete this branch. GitHub can stop serving a commit that no branch holds, and the tests' links with it.
- A new card, or a changed one, is a new commit here. The tests then move to that commit's SHA.

Contact: ivicentijevicTT on GitHub.
