# How Training Finds the Right Weights

[Watch the video](video.mp4) (10 min 37 s, with captions) · [Read the video script](script.md) · [Captions file](captions.srt)

The network from [Lecture 4](../04-code-an-rnn-from-scratch/README.md) translates "ice melts" as "fond glace la", because its weights are random. This video follows the same network as training changes its 49 weights. It covers:

1. Why training needs pairs of a sentence and its correct translation.
2. The cross-entropy loss, which measures how wrong the network is.
3. The loss at every time step, and teacher forcing.
4. The gradient of one weight, and what its sign and size tell us.
5. Gradient descent and the learning rate.
6. Backpropagation: from the loss to the logits, the chain rule, and back through time.
7. Repeating the steps until the network writes "la glace fond".

The numbers come from a real training run of the Lecture 4 network, with seed 42 and a learning rate of 0.5.
