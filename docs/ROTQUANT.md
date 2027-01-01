# RotQuant: a context cache at half a bit a number that the model reads while it is packed

*balrog4arc, 31 December 2026. Describes RotQuant as of version 0.2.2. Version 0.2.1 had it for the four 35B models only.*

## Summary

While a language model works, it keeps keys and values for every token it has read. This cache grows with the text and competes with the model for video memory. RotQuant stores it at about 1, 0.5 or 0.25 bit a number, and the attention kernels read it in that form, without unpacking it first.

With Qwen3.6-35B on an Intel Arc A770M (16 GB), a token takes 704 bytes at half a bit instead of about 10,560 in int8. After a text of 103,067 tokens the model still found 20 of 20 hidden numbers. The price is speed: it read 333 tokens a second instead of 706, and wrote 38 instead of about 50.

The step that made sizes below 1 bit usable is small. Coarse rounding makes keys shorter, and shortened keys lose the attention to tokens that are stored more exactly. Storing a corrected length for each token and layer repairs this and costs nothing when reading.

## Method

**One code for all layers.** The keys that all attending layers keep of one token are put side by side, and the values likewise. In Qwen3.6-35B these are 10 layers with 2 key/value heads of 256 numbers, so 5,120 numbers each. Every layer's part is first brought to the same length, which is stored apart, and an average is taken off.

**A rotation, learned once for each model.** The server lets the model read about 90,000 characters of text and works out the principal directions of its keys and values. After turning a token's numbers into these directions, few of them carry nearly all of the energy. Nothing is trained, and the model's weights stay as they are. On our test PC this took one to four minutes, and the table is 63 MB.

**Rotary positions stay in place.** A part of each key is turned by the token's position. We mix those numbers only within one frequency, by complex rotations. Such rotations can be swapped with the turning by position, so keys are packed and read just as they stand in the cache.

**Bits where they count.** Every direction gets a whole number of bits from 0 to 8, where they lower the error most. Keys get 62% of all bits. With an even split the model looks in the wrong place long before the values are too coarse. At a quarter bit, 1,096 of the 5,120 directions of the keys are kept, and 718 of the values.

**Reading without unpacking.** The codes are cut into digits of 2 bits and 1 bit, which the card's matrix units multiply directly with 8-bit numbers. A question is turned into the code's terms once. After that, each packed token costs only a few of these products. The weighted sum of the values is formed in the code's terms as well and turned back at the end.

**The newest tokens wait in int8.** A token can be packed only when all layers are done with it. So the newest 1,024 to 4,096 tokens stay in int8, and the attention over both parts is joined.

## Why small sizes failed at first

Our first version found 20 of 20 numbers at half a bit in one text. In a text of another kind it found none of those that stood in the packed part.

Let $k$ be a layer's true key and $\hat k$ what the code makes of it. Rounding and dropped directions make $\hat k$ behave like a projection of $k$, so the product $\langle k, \hat k\rangle$ is smaller than $\langle k, k\rangle$. A question that fits the key well then gets too low a score. If all tokens lost the same share, little would change. But they stand beside tokens in int8, which lose nothing, and the softmax turns a small difference in scores into a large one in weights.

So we store with each token and layer the length at which that product is right:

$$g = \frac{\langle k, k\rangle}{\langle k, \hat k\rangle}, \qquad \text{score}(q, k) \approx g\,\langle q, \hat k\rangle$$

The length is stored anyway, so $g$ is multiplied into it when the token is packed. On average, $g$ was about 1.1 at 1 bit, 1.2 at half a bit and 1.3 at a quarter, and up to 1.46 in one layer.

Our first attempt at a repair went the wrong way. It kept a third of the tokens at 1 bit, chosen by how much they lost. Those tokens then took the attention from all others.

We compared the variants on saved caches with every token packed: four texts (documentation, made-up prose in three languages, a mix of 12 languages and records, program code), each with 10 hidden numbers and 10 hidden things in words.

| Variant | Found, of 80 |
|---|---|
| 1 bit, lengths not corrected | 79 |
| Half a bit, not corrected | 72 |
| Half a bit, a third of the tokens at 1 bit, not corrected | 53 |
| **Half a bit, corrected** | **79** |
| **A quarter bit, corrected** | **75** |

At an eighth of a bit it breaks down, with the correction too: 10 of 60 on three of the texts.

## Results

Qwen3.6-35B-A3B on an Arc A770M with 16 GB, a context of 131,072 tokens and no thinking. 20 numbers are hidden in the text and asked for one by one. Text 1 is documentation of this project; about a quarter of the learning text stands in it, too. Text 2 is made-up prose in German, French and English and shares nothing with the learning text.

| | int8 | 1 bit | half a bit | a quarter bit |
|---|---|---|---|---|
| Bytes a token | about 10,560 | 1,328 | 704 | 376 |
| Cache at 262,144 tokens | 2.6 GiB | 0.33 GiB | 0.17 GiB | 0.09 GiB |
| **Text 1, 74,079 tokens:** found | 20 | 20 | 20 | 19 |
| reads / writes, tokens a second | 855 / 53 | 276 / 34 | 414 / 42 | 571 / 47 |
| **Text 2, 103,067 tokens:** found | 20 | 20 * | 20 | 16 |
| reads / writes, tokens a second | 706 / 50 | 202 / 28 * | 333 / 38 | 485 / 46 |

\* Measured before the lengths were corrected.

All of these are with the first table, learned from our documentation and code. Since 2026-12-31 the server learns from a more varied text: a dozen languages, letters, tables, documentation and code. The same prompts at a quarter bit with both tables, on made-up prose:

| A quarter bit, found of 20 | First table | Varied text |
|---|---|---|
| 88,693 tokens | 18 | **20** |
| 103,067 tokens | 17 | **20** |

The speed is the same with both.

The bytes a token include the lengths, so the real sizes are 1.04, 0.55 and 0.29 bits a number. The int8 window for the newest tokens and the table add about 0.1 GiB.

Half a bit found as much as 1 bit in these long texts, at half the size, and it is faster because there is less to read. Three other models of the same family found 20 of 20 at half and at a quarter bit after 8,465 tokens. Six answers of 3,000 tokens each showed no loops. [All measurements](../results-rotquant-a770m.txt).

## Models with more attending layers

Qwen3.8-27B has 16 attending layers with 4 key/value heads each, so 16,384 keys a token instead of 5,120. Each layer has to read the whole code that it shares. With one code for all 16, that would be about four times the work of a layer in the 35B.

So the layers share a code in groups of four. This is the energy lost on another text than the one learned from, as an average over the groups:

| Layers that share a code | Keys, half a bit | Keys, a quarter bit | Values, half a bit | Values, a quarter bit |
|---|---|---|---|---|
| 8 | 17% | 24% | 30% | 39% |
| **4** | **18%** | **26%** | **31%** | **40%** |
| 2 | 20% | 30% | 33% | 44% |

At 131,072 packed tokens, a layer of the 27B now takes 1.47 ms for one question token, the same as a layer of the 35B. (The table was measured with at most 384 directions for each layer; the released tables keep more, which helps the values.)

Results with Qwen3.8-27B ASCII-Condensed and text 2, a context of 131,072 tokens and no drafter:

| | tq4 | half a bit | a quarter bit |
|---|---|---|---|
| Bytes a token | 16,896 | 2,184 | 1,152 |
| Cache at 262,144 tokens | 4.12 GiB | 0.53 GiB | 0.28 GiB |
| **9,768 tokens:** found, of 20 | 20 | 20 | 18, with the table from the varied text 20 |
| writes code / prose, tokens a second | 15.7 / 14.4 | 14.5 / 13.5 | 14.6 / 14.0 |
| **103,485 tokens:** found, of 20 | 20 | 20 | 20, with the table from the varied text |
| reads, tokens a second | 202 | 102 | 137 * |
| writes code / prose, tokens a second | 8.8 / 9.1 | 9.1 / 9.1 | 9.7 / not measured |

\* The card was at its limit of 80 °C and slowed down for a part of this.

Behind the long text, half a bit writes as fast as TurboQuant at 4 bits. Reading takes twice as long. Swift 1.5 and Bonsai Swift, two models of the same shape, found 20 of 20 at half a bit after 8,465 tokens. Three answers of 3,000 tokens with ASCII-Condensed showed no loops.

## Inkling and the Coder models

The next models were measured the same way with made-up prose as text 2, on 2026-12-30 and 31. All ran with 131,072 tokens of context:

| | Format | Found of 20, short text | Found of 20, long text | Reads the long text, tokens a second | Writes behind it, code / prose |
|---|---|---|---|---|---|
| **Inkling-2-Mini** (8,644 and 91,094 tokens) | int8 | 20 | 20 | not noted | 18.5 / 17.3 |
| | 1 bit | 20 | 20 | not noted | 21.1 / 21.6 |
| | 0.75 bit | 20 | 20 | 158 | 23.4 / 22.3 |
| | half a bit | 20 | **15** | 218 | 26.0 / 24.1 |
| **Qwen3-Coder-Next** REAM (9,176 and 96,755) | int8 | 20 | 20 | 419 | 20.3 / 25.9 |
| | 1 bit | 20 | 20 | 208 | 15.5 / 19.8 |
| | half a bit | 20 | 20 | 305 | 18.6 / 25.0 |
| **Qwen3-Coder-Next** REAP192 (9,176 and 96,755) | int8 | 20 | 20 | 613 | 34.9 / 56.9 |
| | half a bit | 20 | 20 | 386 | 34.1 / 35.1 |
| **Qwen3.8 Coder** (8,465 and 88,693) | int8 | 20 | 20 | 373 | 15.8 / 17.9 |
| | 1 bit | 20 | 20 | 198 | 14.4 / 15.9 |
| | half a bit | 20 | 20 | 257 | 15.5 / 16.5 |

- **Inkling needs more bits.** It runs a part of its layers three times, and 8 of its 48 attention steps look at the whole text. Half a bit loses facts in a long text, and a quarter bit found 5 of 20 in the short one and none in the long one. So Inkling has a size of its own, 0.75 bit, and the quarter is hidden. Behind the long text it writes faster than with int8.
- **A varied text gives a better table.** The first Inkling table was learned from our documentation and code. A text of the same length with a dozen languages, letters, tables and code lost less: 14.0% instead of 16.4% of the keys' energy in one group of layers and 9.6% instead of 10.9% in the other. With both texts together (13.5% and 9.1%), half a bit found 15 of 20 in the long text instead of 13. The server now learns from the varied text. The rows for 0.75 and half a bit above are with the table from both.
- **All ten models with the new table.** Each found 20 of 20 in a short text at half a bit (Inkling at 0.75), except for one miss with a distill, see Limits. Three answers of up to 3,000 tokens each showed no loops with Qwen3.6-35B, ASCII-Condensed, Inkling and Qwen3-Coder-Next.
- **The saving is smaller than the cache.** RotQuant needs tables and working memory of its own, about 0.6 GiB for Qwen3-Coder-Next by our calculation. With the Qwen3.8 Coder, half a bit left 8.94 GiB for experts instead of 7.83.

## Limits

- **It is slower than int8** in every case we measured on the 35B and the Coder models, and reads prompts at half the speed of tq4 on the 27B. It pays when the context would not fit otherwise, or when the memory it frees is worth more elsewhere.
- **A quarter bit is lossy.** It loses 28% to 40% of the energy of the values. With the first table, up to a fifth of the numbers in a long text came back wrong or not at all. With the table from the varied text all of them were found in the four texts we tried with the 35B and the 27B, but a loss this large can still show elsewhere.
- **Half a bit can lose a fact, too.** With one of the Qwen3.8 distills it found 99 of 100 numbers over five runs of the short text; int8 found the missing one. Inkling at 0.75 bit gave one wrong number in a text full of figures, where int8 and 1 bit were right.
- **The wording of replies differs** a little from int8, at every size.
- **Only ten models so far**: Qwen3.6-35B, its REAP50 version and two Qwen3.8 35B distills, the three 27B models, Inkling-2-Mini and the two Coder models above.
- **Our test is narrow.** It asks for facts that stand in the text word for word. We did not run public benchmarks, and we did not measure reasoning over long texts.
- **A saved conversation needs its table.** The packed code means nothing without the rotation that made it. The file remembers its table by a fingerprint, and with another table the conversation is read again.
- **One card, one PC.** Nothing here was measured on other hardware.

## Where the ideas come from

- That all layers can share one code for each token, and that attention can read this code without unpacking it, is from **The 2KB Token** ([arXiv 2612.40502](https://arxiv.org/abs/2612.40502)). It trains an encoder and a decoder for each model, for hours on a GPU, and runs on NVIDIA cards. We worked from the paper alone, without its code. What we add is a rotation in place of the training, uneven bits, and kernels for Intel's matrix units.
- That a stored length should make the product with the true vector right is the idea of **RaBitQ** ([arXiv 2405.12497](https://arxiv.org/abs/2405.12497)), a method for vector search.

**Similar work, not used.** NVIDIA's **KVTC** ([arXiv 2511.01815](https://arxiv.org/abs/2511.01815)) is earlier and codes in much the same way: one rotation over all layers, found without training, and uneven bits. It is made for storing and moving caches and unpacks them before the model uses them. RotQuant was written without its paper or code, though the AI that wrote it with us may have known of it from its training. [xKV](https://arxiv.org/abs/2503.18893), [CommonKV](https://arxiv.org/abs/2508.16134) and [XQuant](https://arxiv.org/abs/2510.11236) also share caches between layers without training.

## Try it

Choose `rq1`, `rq05` or `rq025` (Inkling: `rq1`, `rq075` or `rq05`) as **Cache format** on the Model page, or start the server with `--kv rq05`. The code is in [src/rotquant.hpp](../src/rotquant.hpp) (packing and reading) and [serve/rotquant.py](../serve/rotquant.py) (the rotation). [src/test_rotquant.cpp](../src/test_rotquant.cpp) compares the kernels with plain arithmetic. How to use it from day to day is in the [full README](FULL_README.md#rotquant-1-a-half-or-a-quarter-bit).
