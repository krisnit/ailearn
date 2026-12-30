# How Softmax Turns Logits into Probabilities

[Watch the video](video.mp4) (7 min 31 s) · [Read the video script](script.md) · [Back to Lecture 3](../README.md)

In [the previous video](../04-how-an-encoder-and-a-decoder-translate/README.md), the decoder wrote “la” because it had the highest logit, 3.70. This video asks how sure the network was, and turns the logits into percentages. The calculations are worked out on the board. It covers:

1. Why one logit alone can't tell us how sure the network is.
2. Why dividing the logits by their total fails.
3. Why e to the power of a number solves the problem of negative logits.
4. The two steps of softmax, worked out for all four choices, which give 95.2% for “la”.
5. The softmax formula, and how it differs from a plain max.
6. Why only the gap between two logits matters.
7. A close race between two words, and why ChatGPT can give different answers to the same question.
8. Softmax at all four time steps of the translation.
