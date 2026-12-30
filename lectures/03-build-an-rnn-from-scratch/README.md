# Lecture 3: Build an RNN from Scratch


The videos for this lecture are short, one per topic. Ready so far: [Vectors and Matrices](01-vectors-and-matrices/README.md), [How an RNN Remembers](02-how-an-rnn-remembers/README.md), [How tanh Controls the Hidden State](03-how-tanh-controls-the-hidden-state/README.md), [How an Encoder and a Decoder Translate](04-how-an-encoder-and-a-decoder-translate/README.md) and [How Softmax Turns Logits into Probabilities](05-how-softmax-turns-logits-into-probabilities/README.md).

[Read the script of the first, full-length video](script.md)

Lecture 2 explained what an RNN does. It reads one word at a time and carries a memory, the hidden state. This lecture opens the box and shows the arithmetic inside. We follow one tiny RNN as it translates the English sentence “ice melts” into the French sentence “la glace fond”. The only maths needed is multiplying and adding.

## Mathematical building blocks: vectors and matrices

A neural network can only work with numbers. An RNN keeps those numbers in two kinds of container, vectors and matrices. Its words and its memory are vectors. Its weights, which are the numbers it learns during training, are kept in matrices.

### What a vector is

A **vector** is a list of numbers in a fixed order. For example, \[5, 1, 8\] is a vector of size 3, because it holds 3 numbers. The order matters, so \[5, 1, 8\] and \[8, 1, 5\] are different vectors.

A vector can be written along a line or stacked as a column. Here is the vector \[5, 1, 8\] as a column.

```math
\begin{bmatrix} 5 \\ 1 \\ 8 \end{bmatrix}
```

Every calculation in this lecture shows its vectors as columns, because that is the form in which a matrix multiplies them. When a sentence mentions a vector, it appears in brackets, as in \[5, 1, 8\]. It is the same vector.

### What a matrix is

A **matrix** is a grid of numbers arranged in rows and columns. Rows run across and columns run down. The **size** of a matrix is its number of rows followed by its number of columns. For example, a matrix with 2 rows and 3 columns is a 2 × 3 matrix, and it holds 6 numbers.

Each number has an address, which is its row and then its column.

![A vector is one list, a matrix is a grid of rows and columns](images/vector-and-matrix.png)

A vector can also be seen as a matrix with only one column or only one row. With one column it is called a **column vector**, and with one row it is called a **row vector**. The vector in the picture is a column vector, so its size as a matrix is 3 × 1.

### Adding two vectors

Two vectors of the same size are added position by position. For example, \[1, 4\] + \[2, 3\] = \[3, 7\], because 1 + 2 = 3 and 4 + 3 = 7. An RNN uses this to join the new word with the old memory.

```math
\begin{bmatrix} 1 \\ 4 \end{bmatrix} + \begin{bmatrix} 2 \\ 3 \end{bmatrix} = \begin{bmatrix} 1 + 2 \\ 4 + 3 \end{bmatrix} = \begin{bmatrix} 3 \\ 7 \end{bmatrix}
```

### Multiplying a matrix by a vector

This is the calculation an RNN repeats most often. A vector goes in, and a new vector comes out. Each row of the matrix produces one number of the answer.

1. Take the first row of the matrix.
2. Multiply its first number by the first number of the vector, its second by the second, and so on.
3. Add those results. The sum is the first number of the answer.
4. Do the same with the next row to get the next number.

In the picture, numbers of the same colour are multiplied together.

![Each row of the matrix gives one number of the answer](images/matrix-times-vector.png)

So the vector \[5, 6\] went in and the vector \[17, 39\] came out.

### What the numbers in the matrix do

The numbers in a row decide how much each input counts. In row 1, the 5 is multiplied by 1 and the 6 by 2, so the 6 counts twice as much. A 0 would ignore that input, and a negative number would make it push the answer down.

This is why a network keeps its weights in matrices. Changing the numbers in the matrix changes what the network does with the same input.

### Two rules to remember

- **The sizes must match.** The matrix needs one column for every number in the vector. The answer has one number for every row. A 4 × 2 matrix therefore takes in 2 numbers and gives out 4.
- **A single 1 picks out a column.** Multiply the matrix above by \[1, 0\]. Row 1 gives 1 × 1 + 2 × 0 = 1, and row 2 gives 3 × 1 + 4 × 0 = 3. The answer \[1, 3\] is the first column of the matrix. The network will use this to look up words.

Here is the second rule written out in full.

```math
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \times 1 + 2 \times 0 \\ 3 \times 1 + 4 \times 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 3 \end{bmatrix}
```

## What the hidden state is

Lecture 2 introduced the hidden state. Everything that follows depends on it, so here it is again, now that you know what a vector is.

The **hidden state** is a vector that holds the RNN’s memory of what it has read so far. For example, after the RNN has read “ice”, its hidden state is a vector that carries information about “ice”.

It changes in a fixed way.

1. Before the first word, the hidden state is all zeros, because the RNN has read nothing.
2. The RNN reads a word and combines it with the current hidden state.
3. The result is a new hidden state, which replaces the old one.
4. The new hidden state is passed to the next step, where the next word is read.

![The hidden state is updated after every word](images/hidden-state-updates.png)

The second hidden state depends on “melts” and also on the hidden state left by “ice”. This is how the RNN remembers earlier words.

The hidden state does not store the words themselves. It stores numbers that the network has learned to use as a summary. No single number has a meaning that a person can easily read.

It is called “hidden” because it stays inside the network. We give the network words and it gives us words back, but the hidden state is only used in between. In this lecture, “memory” and “hidden state” mean the same thing.

We will calculate the numbers in this picture later, one step at a time.

### Why our hidden state is a 2 × 1 vector

The size 2 × 1 has two parts. The 1 is there because a column vector has one column. The 2 is the number of values the memory can hold, and it is a choice made by the person who designs the network.

We chose 2 for two reasons.

1. **You can follow every calculation by hand.** With 2 numbers, the memory matrix has 2 × 2 = 4 weights. With 1,000 numbers, it would have 1,000 × 1,000 = 1,000,000 weights.
2. **It is the smallest size that works for this network.** The decoder must choose between four items, which are “la”, “glace”, “fond” and END. Two numbers can form four patterns of plus and minus, so each item gets its own pattern. These are the patterns our trained decoder uses.

| Item | First number | Second number |
| --- | --- | --- |
| la | plus | minus |
| glace | minus | minus |
| fond | minus | plus |
| END | plus | plus |

One number could only be plus or minus. In our network, that would allow it to choose only two different items.

The 2 has nothing to do with “ice melts” having 2 words. A sentence of 50 words would still use a hidden state of 2 numbers in this network. The size also stays the same at every step, because each new hidden state goes back into the same memory matrix.

Real networks use a much larger hidden state, because they must remember far more. Sutskever’s 2014 translator used [1,000 cells in each layer](https://arxiv.org/pdf/1409.3215). A larger hidden state can hold more information, but it needs more weights, more training examples and more computing time. Designers usually try a few sizes and keep the one that works best.

## Encoder-decoder architecture overview

Translation has a problem that guessing the next word does not have. The two sentences can have different lengths. “Ice melts” has 2 words, but “la glace fond” has 3, because French needs the word for “the”.

An **encoder-decoder** solves this by splitting the job between two RNNs. For example, a human interpreter listens to the whole sentence first and only then starts speaking.

- The **encoder** is the RNN that listens. It reads the English words one by one and writes no French.
- The **decoder** is the RNN that speaks. It writes the French words one by one.

The only thing that passes between them is the encoder’s last hidden state. It is the interpreter’s memory of the sentence at the moment they begin to speak.

![The encoder reads, then the decoder writes one word at a time](images/encoder-decoder.png)

Two of the items in the picture are signals and not French words. **START** tells the decoder to begin, because at the first step it has no earlier French word to read. **END** is how the decoder says that the sentence is finished.

Two teams published this design for translation in 2014, one led by [Kyunghyun Cho](https://arxiv.org/abs/1406.1078v3) and one led by [Ilya Sutskever](https://arxiv.org/pdf/1409.3215). They used gated RNNs, like the GRU and LSTM from Lecture 2. We build with the basic RNN first, because every gate in a GRU or an LSTM uses the same kind of calculation.

## Trainable parameters and weight matrices

A **trainable parameter** is a number inside the network that training can change. For example, if a weight of 0.3 leads to wrong answers, training may move it to 0.4. The input words are not trainable, because they are given to the network from outside.

A **weight matrix** is a matrix whose numbers are trainable parameters. These are the weights from Lecture 2, arranged in grids. Each one takes in a vector and gives out a new one.

Our tiny translator has five of them.

| Weight matrix | Short name | What it turns into what | Size (rows × columns) | Weights |
| --- | --- | --- | --- | --- |
| Encoder input | Wxh | English word into memory numbers | 2 × 2 | 4 |
| Encoder memory | Whh | Old memory into memory numbers | 2 × 2 | 4 |
| Decoder input | Wxh, decoder’s own | Previous French word into memory numbers | 2 × 4 | 8 |
| Decoder memory | Whh, decoder’s own | Old memory into memory numbers | 2 × 2 | 4 |
| Output | Why | Memory into one score per French word | 4 × 2 | 8 |

The short names say what goes in and what comes out. The letter x is the input word, h is the hidden state and y is the output. So Wxh goes from x to h, and Why is read as “W, h to y”, not as the English word “why”.

The sizes come from three choices. We gave the hidden state 2 numbers, and the encoder knows 2 English words. The decoder can read 4 items and choose between 4 items.

That makes 28 weights in total. Sutskever’s 2014 translator had [384 million parameters](https://arxiv.org/pdf/1409.3215), but they were used for the same purpose.

Most real RNNs also use a **bias**. A bias is a trainable number that is added after the multiplications. For example, if the multiplications give 0.68 and the bias is 0.10, the result becomes 0.78. This lets the network shift a result up or down whatever the input is. Our tiny network was trained without biases, so its calculations do not contain any.

## The role of the hidden state

The **hidden state** is the vector that carries the RNN’s memory, as explained earlier. In our translator it is 2 numbers long. This section looks at what it does inside the encoder and the decoder. After the encoder has read “ice melts”, it is \[0.59, 0.59\]. The next section shows where those numbers come from.

The hidden state has a different job at each stage.

1. **In the encoder, it collects the meaning.** It starts as \[0, 0\], because nothing has been read yet. Each English word updates it.
2. **At the handover, it is the whole message.** The decoder never sees the English words. It receives only the encoder’s last hidden state and uses it as its own starting memory.
3. **In the decoder, it keeps track of progress.** It carries what the sentence means and how much of it has been written. This helps the decoder write “glace” after “la” and then stop after “fond”.

Weights and the hidden state are easy to mix up, because both are numbers inside the network.

|  | Weights | Hidden state |
| --- | --- | --- |
| What it holds | How to combine the inputs | What has been read or written so far |
| Kind of container | Matrices | A vector |
| When it changes | Only during training | At every word |
| After the sentence ends | Stays the same | Starts again from \[0, 0\] for a new sentence |

The handover is also the weak point. In Lecture 2, the memory was a glass that never gets bigger, and new words watered down the early ones. Here the whole English sentence must fit into that one glass before the decoder writes anything.

## Hidden state calculation and decoder input

### Turning a word into numbers

A matrix can only multiply numbers, so each word needs a vector. A **one-hot vector** has one place for every known word, with a 1 in that word’s place and 0 everywhere else. Our encoder knows two words, so “ice” is \[1, 0\] and “melts” is \[0, 1\].

```math
\text{ice} = \begin{bmatrix} 1 \\ 0 \end{bmatrix} \qquad \text{melts} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}
```

The first section showed that a vector with a single 1 picks out one column of a matrix. Each word is such a vector, so **each word has its own column of weights**.

### The encoder’s two steps

These are the encoder’s two matrices after training.

| Encoder input matrix | ice | melts |
| --- | --- | --- |
| Memory number 1 | 0.3 | 0.6 |
| Memory number 2 | 0.2 | 0.6 |

| Encoder memory matrix | Old number 1 | Old number 2 |
| --- | --- | --- |
| Memory number 1 | 0.2 | 0.1 |
| Memory number 2 | 0.2 | 0.1 |

Each step has four parts. The word is multiplied by the input matrix, the old memory is multiplied by the memory matrix, the two results are added, and the sum is squashed. Squashing is explained right after these two steps.

#### Step 1 reads “ice”

First, multiply the input matrix by the vector for “ice”. The single 1 picks out the first column.

```math
\begin{bmatrix} 0.3 & 0.6 \\ 0.2 & 0.6 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.3 \times 1 + 0.6 \times 0 \\ 0.2 \times 1 + 0.6 \times 0 \end{bmatrix} = \begin{bmatrix} 0.30 \\ 0.20 \end{bmatrix}
```

Next, multiply the memory matrix by the old memory. Nothing has been read yet, so the old memory is all zeros and the result is all zeros.

```math
\begin{bmatrix} 0.2 & 0.1 \\ 0.2 & 0.1 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.2 \times 0 + 0.1 \times 0 \\ 0.2 \times 0 + 0.1 \times 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}
```

Then add the two results.

```math
\begin{bmatrix} 0.30 \\ 0.20 \end{bmatrix} + \begin{bmatrix} 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.30 \\ 0.20 \end{bmatrix}
```

Finally, squash each number. This gives the hidden state after “ice”.

```math
\tanh \begin{bmatrix} 0.30 \\ 0.20 \end{bmatrix} = \begin{bmatrix} 0.29 \\ 0.20 \end{bmatrix}
```

#### Step 2 reads “melts”

First, multiply the input matrix by the vector for “melts”. This time the single 1 picks out the second column.

```math
\begin{bmatrix} 0.3 & 0.6 \\ 0.2 & 0.6 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 0.3 \times 0 + 0.6 \times 1 \\ 0.2 \times 0 + 0.6 \times 1 \end{bmatrix} = \begin{bmatrix} 0.60 \\ 0.60 \end{bmatrix}
```

Next, multiply the memory matrix by the old memory. The old memory is the hidden state from step 1, so this is where “ice” is remembered.

```math
\begin{bmatrix} 0.2 & 0.1 \\ 0.2 & 0.1 \end{bmatrix} \begin{bmatrix} 0.29 \\ 0.20 \end{bmatrix} = \begin{bmatrix} 0.2 \times 0.29 + 0.1 \times 0.20 \\ 0.2 \times 0.29 + 0.1 \times 0.20 \end{bmatrix} = \begin{bmatrix} 0.08 \\ 0.08 \end{bmatrix}
```

Then add the two results.

```math
\begin{bmatrix} 0.60 \\ 0.60 \end{bmatrix} + \begin{bmatrix} 0.08 \\ 0.08 \end{bmatrix} = \begin{bmatrix} 0.68 \\ 0.68 \end{bmatrix}
```

Finally, squash each number. This gives the hidden state after “ice melts”, which is the encoder’s last hidden state.

```math
\tanh \begin{bmatrix} 0.68 \\ 0.68 \end{bmatrix} = \begin{bmatrix} 0.59 \\ 0.59 \end{bmatrix}
```

The picture shows all four parts of step 2 together.

![A new memory is made from the new word and the old memory](images/encoder-step-two.png)

The new word and the old memory each pass through their own matrix, and then they are joined. This is what Lecture 2 meant by “combines the word with the hidden state”.

### What squashing does

The squashing is done by a function called **tanh** (say “tan-aitch”). It takes any number and returns one between −1 and 1. Small numbers hardly change, and large ones are held back.

| Number in | After tanh |
| --- | --- |
| 0.30 | 0.29 |
| 0.68 | 0.59 |
| 1.59 | 0.92 |
| 5.00 | 0.9999 |

It is like a volume knob that cannot turn past its maximum. The memory goes back into the next step again and again, so without a limit its numbers could keep growing. Tanh also lets the network learn patterns that adding and multiplying alone cannot capture.

The whole step can be written in one line. The small t means “at this step”, and t−1 means “at the step before”.

```math
h_t = \tanh(W_{xh}\,x_t + W_{hh}\,h_{t-1})
```

### What goes into the decoder

The decoder does the same calculation with its own two matrices. Only its inputs differ.

- **Its first old memory** is the encoder’s last hidden state, \[0.59, 0.59\].
- **Its first input word** is START.
- **Its later input words** are the words it has just written. After it writes “la”, the next input is “la”.

| Decoder input matrix | START | la | glace | fond |
| --- | --- | --- | --- | --- |
| Memory number 1 | 0.7 | −0.4 | −0.4 | 0.4 |
| Memory number 2 | −0.7 | −0.4 | 0.4 | 0.4 |

| Decoder memory matrix | Old number 1 | Old number 2 |
| --- | --- | --- |
| Memory number 1 | 0 | 1.5 |
| Memory number 2 | −1.6 | 0 |

Here is its first step.

First, multiply the decoder input matrix by the vector for START. START is the first of the four items the decoder can read, so its vector has a 1 in the first place. It picks out the first column.

```math
\begin{bmatrix} 0.7 & -0.4 & -0.4 & 0.4 \\ -0.7 & -0.4 & 0.4 & 0.4 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.70 \\ -0.70 \end{bmatrix}
```

Next, multiply the decoder memory matrix by the old memory, which came from the encoder.

```math
\begin{bmatrix} 0 & 1.5 \\ -1.6 & 0 \end{bmatrix} \begin{bmatrix} 0.59 \\ 0.59 \end{bmatrix} = \begin{bmatrix} 0 \times 0.59 + 1.5 \times 0.59 \\ -1.6 \times 0.59 + 0 \times 0.59 \end{bmatrix} = \begin{bmatrix} 0.89 \\ -0.94 \end{bmatrix}
```

Then add the two results.

```math
\begin{bmatrix} 0.70 \\ -0.70 \end{bmatrix} + \begin{bmatrix} 0.89 \\ -0.94 \end{bmatrix} = \begin{bmatrix} 1.59 \\ -1.64 \end{bmatrix}
```

Finally, squash each number. This is the decoder’s first hidden state.

```math
\tanh \begin{bmatrix} 1.59 \\ -1.64 \end{bmatrix} = \begin{bmatrix} 0.92 \\ -0.93 \end{bmatrix}
```

These two numbers are still memory. Nobody can read a French word in them yet, so the decoder needs one more matrix.

## Output matrix and logits

The **output matrix** turns the hidden state into one score for every word the decoder could write. It has one row per word. Our decoder can choose from “la”, “glace”, “fond” and END, so the matrix has 4 rows.

A **logit** is one of these raw scores. A higher logit means the network favours that word more. For example, “la” gets the logit 3.70 at the decoder’s first step.

The hidden state at that step is \[0.92, −0.93\]. Each row is multiplied by it in the usual way.

```math
\begin{bmatrix} 2.0 & -2.0 \\ -1.9 & -1.9 \\ -1.9 & 1.9 \\ 1.9 & 1.9 \end{bmatrix} \begin{bmatrix} 0.92 \\ -0.93 \end{bmatrix} = \begin{bmatrix} 3.70 \\ 0.02 \\ -3.52 \\ -0.02 \end{bmatrix}
```

The table shows how each row gives its logit.

| Word | Its row in the output matrix | Multiply | Add | Logit |
| --- | --- | --- | --- | --- |
| la | 2.0, −2.0 | 2.0 × 0.92 and −2.0 × −0.93 | 1.840 + 1.860 | **3.70** |
| glace | −1.9, −1.9 | −1.9 × 0.92 and −1.9 × −0.93 | −1.748 + 1.767 | 0.02 |
| fond | −1.9, 1.9 | −1.9 × 0.92 and 1.9 × −0.93 | −1.748 − 1.767 | −3.52 |
| END | 1.9, 1.9 | 1.9 × 0.92 and 1.9 × −0.93 | 1.748 − 1.767 | −0.02 |

“La” wins because its row matches the pattern of the hidden state. The first number is positive in both and the second is negative in both. Two negatives multiplied together give a positive, so both parts push the score up. The row for “fond” has the opposite pattern, so both parts push it down.

```math
\text{logits}_t = W_{hy}\,h_t
```

Logits have no fixed scale. They can be negative or larger than 1, and they do not add up to anything in particular. They rank the words, but 3.70 alone does not tell you how confident the network is.

## Softmax: a worked example

**Softmax** is a calculation that turns logits into probabilities. The results are all above 0 and add up to 100%. For example, it turns the logit 3.70 for “la” into 95.2%.

The obvious idea is to divide each logit by the total. Here the total is 3.70 + 0.02 − 3.52 − 0.02 = 0.18. That would give “la” a chance of more than 2,000% and “fond” a negative chance, which makes no sense.

Softmax makes every score positive first and divides afterwards.

1. **Raise e to the power of each logit.** The number e is a constant, about 2.718. The result is always positive, and a higher logit always gives a higher result.
2. **Add up the results.**
3. **Divide each result by the total.** This gives each word its share, like slices of one pizza.

| Word | Logit | Step 1, e to that power | Step 3, divide by the total | Chance |
| --- | --- | --- | --- | --- |
| la | 3.70 | 40.45 | 40.45 ÷ 42.48 = 0.952 | **95.2%** |
| glace | 0.02 | 1.02 | 1.02 ÷ 42.48 = 0.024 | 2.4% |
| fond | −3.52 | 0.03 | 0.03 ÷ 42.48 = 0.001 | 0.1% |
| END | −0.02 | 0.98 | 0.98 ÷ 42.48 = 0.023 | 2.3% |
| Total (step 2) |  | 42.48 |  | 100% |

The negative logit for “fond” became a small positive number, so its chance is tiny but not negative. Softmax also widens the gaps. Adding 1 to a logit multiplies its step 1 result by about 2.7.

```math
\text{chance of word } i = \frac{e^{\text{logit}_i}}{\text{sum of } e^{\text{logit}} \text{ over all words}}
```

The decoder picks the most likely word, so it writes “la”. This picture puts the full step together.

![One full decoder step, from START to the word “la”](images/full-decoder-step.png)

The new memory is used twice. It produces this step’s word, and it is also passed to the next step. The decoder then repeats the same work with the word it has just written.

| Decoder step | Input word | New hidden state | Word chosen | Its chance |
| --- | --- | --- | --- | --- |
| 1 | START | \[0.92, −0.93\] | la | 95% |
| 2 | la | \[−0.95, −0.95\] | glace | 95% |
| 3 | glace | \[−0.95, 0.96\] | fond | 95% |
| 4 | fond | \[0.95, 0.96\] | END | 95% |

At step 4 the decoder chooses END, so it stops. The translation is “la glace fond”.

### Decoder steps 2, 3 and 4 in full

The matrices are the same in every step. Only the input word and the old memory change.

#### Step 2 reads “la”

“La” is the second item the decoder can read, so it picks out the second column of the input matrix. The old memory is the hidden state from step 1.

```math
\begin{bmatrix} 0.7 & -0.4 & -0.4 & 0.4 \\ -0.7 & -0.4 & 0.4 & 0.4 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} -0.40 \\ -0.40 \end{bmatrix}
```

```math
\begin{bmatrix} 0 & 1.5 \\ -1.6 & 0 \end{bmatrix} \begin{bmatrix} 0.92 \\ -0.93 \end{bmatrix} = \begin{bmatrix} 0 \times 0.92 + 1.5 \times (-0.93) \\ -1.6 \times 0.92 + 0 \times (-0.93) \end{bmatrix} = \begin{bmatrix} -1.40 \\ -1.47 \end{bmatrix}
```

```math
\begin{bmatrix} -0.40 \\ -0.40 \end{bmatrix} + \begin{bmatrix} -1.40 \\ -1.47 \end{bmatrix} = \begin{bmatrix} -1.80 \\ -1.87 \end{bmatrix} \qquad \tanh \begin{bmatrix} -1.80 \\ -1.87 \end{bmatrix} = \begin{bmatrix} -0.95 \\ -0.95 \end{bmatrix}
```

The output matrix turns this hidden state into logits, and softmax turns the logits into chances.

| Word | Logit | Chance |
| --- | --- | --- |
| la | 0.00 | 2.6% |
| glace | 3.61 | **94.8%** |
| fond | 0.00 | 2.6% |
| END | −3.61 | 0.1% |

The decoder writes “glace”.

#### Step 3 reads “glace”

“Glace” picks out the third column. The old memory is the hidden state from step 2.

```math
\begin{bmatrix} 0.7 & -0.4 & -0.4 & 0.4 \\ -0.7 & -0.4 & 0.4 & 0.4 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 1 \\ 0 \end{bmatrix} = \begin{bmatrix} -0.40 \\ 0.40 \end{bmatrix}
```

```math
\begin{bmatrix} 0 & 1.5 \\ -1.6 & 0 \end{bmatrix} \begin{bmatrix} -0.95 \\ -0.95 \end{bmatrix} = \begin{bmatrix} 0 \times (-0.95) + 1.5 \times (-0.95) \\ -1.6 \times (-0.95) + 0 \times (-0.95) \end{bmatrix} = \begin{bmatrix} -1.43 \\ 1.52 \end{bmatrix}
```

```math
\begin{bmatrix} -0.40 \\ 0.40 \end{bmatrix} + \begin{bmatrix} -1.43 \\ 1.52 \end{bmatrix} = \begin{bmatrix} -1.83 \\ 1.92 \end{bmatrix} \qquad \tanh \begin{bmatrix} -1.83 \\ 1.92 \end{bmatrix} = \begin{bmatrix} -0.95 \\ 0.96 \end{bmatrix}
```

| Word | Logit | Chance |
| --- | --- | --- |
| la | −3.82 | 0.1% |
| glace | −0.02 | 2.5% |
| fond | 3.63 | **94.9%** |
| END | 0.02 | 2.6% |

The decoder writes “fond”.

#### Step 4 reads “fond”

“Fond” picks out the fourth column. The old memory is the hidden state from step 3.

```math
\begin{bmatrix} 0.7 & -0.4 & -0.4 & 0.4 \\ -0.7 & -0.4 & 0.4 & 0.4 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 0.40 \\ 0.40 \end{bmatrix}
```

```math
\begin{bmatrix} 0 & 1.5 \\ -1.6 & 0 \end{bmatrix} \begin{bmatrix} -0.95 \\ 0.96 \end{bmatrix} = \begin{bmatrix} 0 \times (-0.95) + 1.5 \times 0.96 \\ -1.6 \times (-0.95) + 0 \times 0.96 \end{bmatrix} = \begin{bmatrix} 1.44 \\ 1.52 \end{bmatrix}
```

```math
\begin{bmatrix} 0.40 \\ 0.40 \end{bmatrix} + \begin{bmatrix} 1.44 \\ 1.52 \end{bmatrix} = \begin{bmatrix} 1.84 \\ 1.92 \end{bmatrix} \qquad \tanh \begin{bmatrix} 1.84 \\ 1.92 \end{bmatrix} = \begin{bmatrix} 0.95 \\ 0.96 \end{bmatrix}
```

| Word | Logit | Chance |
| --- | --- | --- |
| la | −0.02 | 2.5% |
| glace | −3.63 | 0.1% |
| fond | 0.02 | 2.6% |
| END | 3.63 | **94.9%** |

The decoder chooses END and stops. The chances in these tables are rounded, so a column can add up to 100.1%.

## Why the matrices must be trained

The steps above work with any numbers in the matrices, but they give a good translation only with the right ones. Nobody types those in. A new network starts with random weights, so its first answers are no better than guesses.

We ran our translator both ways. This is the chance it gave to the correct word at each step.

| Correct word | Before training | After training |
| --- | --- | --- |
| la | 21% | 95% |
| glace | 15% | 95% |
| fond | 15% | 95% |
| END | 14% | 95% |

With four choices, blind guessing gives each word 25%. The untrained network did no better than that. Its favourite first word was “glace”, at 31%.

**Training** means showing the network examples with known answers and adjusting its weights to make those answers more likely. One round works like this.

1. **Predict.** The network reads “ice melts” and gives a chance to every French word at every step.
2. **Compare.** Its chance for each correct word is checked. A low chance counts as a large mistake.
3. **Find the gradient.** This is the feedback from Lecture 2, like the taster who says “less salt, more pepper”. It tells each weight whether to go up or down.
4. **Adjust.** All five matrices change a little, and the next round begins.

During training, the decoder’s next input is the correct word, even if its own guess was wrong. Otherwise one early mistake would spoil every step after it. This is called **teacher forcing**. The table above was measured in this way.

The encoder and the decoder are trained together. The encoder is never told what a good hidden state looks like. It learns to write memories that help the decoder choose the right words.

Our translator saw only this one sentence, a few thousand times, so it has memorised it. It cannot translate anything else. A real translator learns from millions of sentence pairs, so its weights have to capture patterns that work for many sentences.

## Q&A: how many decoder blocks are there?

**Is there one decoder block for each output word?** In the drawing, yes. In the network, there is only one. Our picture shows four decoder boxes because the decoder runs four times, for “la”, “glace”, “fond” and END. All four boxes are the same block with the same three matrices, drawn once for each time it is used.

**Must the encoder and decoder have the same number of steps?** No. Ours has 2 encoder steps and 4 decoder steps. The number of encoder steps depends on the input sentence, and the number of decoder steps depends on the output.

**Who decides how many decoder steps to run?** The decoder does, by choosing END. Nobody knows the number in advance. Real systems also set a maximum length, in case END never comes.

**Does a longer sentence need more weights?** No. It needs more steps, and each step reuses the same matrices. This is why one RNN can handle sentences of any length.

**Can a network have several decoder blocks?** Yes, if they are stacked in layers. A **layer** is a separate block with its own weights, and it takes the hidden state of the layer below as its input. Sutskever’s 2014 translator had [four layers](https://arxiv.org/pdf/1409.3215). The designer chooses the number of layers before training, and it does not depend on the length of the sentence.

## Check your understanding

1. A matrix has the rows \[1, 2\] and \[3, 4\]. What do you get when you multiply it by the vector \[2, 1\]?
2. “Fond” had the logit −3.52. Does that mean its probability is negative?
3. A friend says, “To translate a 50-word sentence, the network needs bigger matrices.” What is wrong with this?
4. We teach the decoder a fifth French word. Which matrices must grow, and how many weights will the network have?

**Answers**

1. Row 1 gives 1 × 2 + 2 × 1 = 4, and row 2 gives 3 × 2 + 4 × 1 = 10. The answer is the vector \[4, 10\].
2. No. A logit is only a raw score. Softmax turned it into a small positive chance, 0.1%.
3. A longer sentence means more steps, and every step reuses the same matrices. The real difficulty is fitting 50 words into a hidden state of fixed size.
4. The output matrix needs one more row to score the new word. The decoder input matrix needs one more column to read it. Each adds 2 weights, so 28 becomes 32.

## Key takeaways

- A vector is an ordered list of numbers, and a matrix is a grid of them. Multiplying a matrix by a vector gives a new vector.
- The encoder reads the input, and the decoder writes the output one word at a time.
- The encoder’s last hidden state is the only thing the decoder receives about the input.
- A new hidden state comes from the new word and the old memory. Each passes through its own matrix, and the sum is squashed by tanh.
- The output matrix gives every possible word a raw score, called a logit.
- Softmax turns the logits into probabilities that add up to 100%.
- Weights change only during training. The hidden state changes at every step.
- The same decoder block is reused for every output word until it chooses END.

## Sources

The translator in this lecture is a toy made for teaching. Its weights came from a real training run and were rounded to one decimal place. Every later result is rounded to two decimals, so you can follow it with a calculator.

- [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/pdf/1409.3215), Sutskever, Vinyals and Le, 2014 (two separate RNNs, last hidden state, end symbol, four layers, 384 million parameters)
- [RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078v3), Cho and colleagues, 2014 (encoder and decoder trained together)
- [Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-neural-networks/rnn.html), Dive into Deep Learning (the hidden state formula, bias and reuse of the same weights)
