# Lesson 0.1: Attention

[Watch the video](video.mp4) (20 min 51 s) · [Read the video script](script.md)

In this lesson we will learn how a word looks back at the earlier words and takes what it needs from them. We will follow two short messages sent to our hotel booking chatbot.

## The question: which mouse?

Suppose a guest sends only one word to the chatbot, “mouse”. What should the chatbot do? It could be the small animal, or the one you use with a computer. From this word alone, nobody can say. Now here is the full message:

> The kitchen for guests has a mouse.

So it is the animal, and the hotel has to do something about it. Now change just one word:

> The computer for guests has a mouse.

This time it is the device, and there is nothing to worry about. The word “mouse” is exactly the same in both messages. You knew what it meant only because you looked back at an earlier word, “kitchen” or “computer”.

The chatbot has to do the same, or it will give the guest the wrong help. How can a network look back?

## One word, one vector

A neural network can only calculate with numbers. So every word is first turned into a **vector**, which is a list of numbers. The vector of a word is called its **embedding**. Each network finds its own numbers during training, so the same word has different embeddings in two separately trained networks. But within one network, words that are used in similar ways usually get similar embeddings.

Once training is over, an embedding is like an entry in the network’s own dictionary. “Mouse” has the same embedding in every message, whether it is in a kitchen or next to a computer. So the embedding alone cannot tell the chatbot which mouse it is.

That information is in the words before “mouse”. So the model needs some way to use them.

## What earlier models lacked

Attention was not the first way to use the earlier words. Let’s see how far the older models get with our first message.

### Models with a fixed window

The simplest way is to give the model the last few words. A [neural network from 2003](https://papers.baulab.info/papers/Bengio-2003.pdf) worked like this. It was a **feedforward network**, which means that the calculation goes in one direction, from the input words to the guess. It keeps no memory of the words outside the window. One version of it looked at the 4 words before the word it had to guess.

Take the 4 words before “mouse” in our message. They are “for guests has a”. “Kitchen” is outside the window, so the model cannot know which mouse it is.

Can’t we make the window longer? We can, but it will always have an edge, and some guest will write a longer message. In that network, every extra position also needs its own trained numbers, so the model keeps growing.

### Recurrent neural networks

A **recurrent neural network**, or **RNN**, has no window. It reads the words one by one and updates its **hidden state** after each word.

The new hidden state replaces the old one, so this single vector has to carry everything the RNN has read so far. Now something from “kitchen” can reach “mouse”, even in a long message. But three problems remain.

1. **The hidden state has a fixed size.** It is like taking notes on one small card. Our message of 7 words may fit. A booking policy of 500 words has to fit on the same card, so many details are lost.
2. **The RNN must decide too early.** When it reads “kitchen”, it does not know that a word like “mouse” will follow. It has to choose what to keep before it knows what will be needed.
3. **The words must wait in a line.** Each hidden state needs the one before it. A GPU is fast because it does many calculations at the same time, but here it cannot work on all the words together.

### Long short-term memory

The [long short-term memory network](https://deeplearning.cs.cmu.edu/S20/document/readings/LSTM.pdf), or **LSTM**, is an improved RNN from 1997. It adds gates, which are small parts that learn what to let into the memory and what to let out. So an important word like “kitchen” can be kept for much longer.

This helps with forgetting. But the memory still has a fixed size, the network still decides early what to keep, and the words still wait in a line.

## Attention: keep every word

All these problems come from the same choice. The past is either cut off, or squeezed into one memory that is updated word by word.

So let’s not squeeze it. We keep one vector for every word, and when we reach “mouse”, we let it look back at all of them and take what it needs. This is called **attention**.

![A fixed window never sees kitchen, and an RNN passes every word through one hidden state. Attention lets mouse look straight at kitchen.](images/which-words-a-model-can-use.jpg)

## Our small example

A real model works with every word of the message, and each word’s embedding has hundreds or thousands of numbers. The 2017 transformer used 512. To see how attention works, we don’t need that many.

So we take the first message and keep only three words. “Mouse” is the word we want to understand, and “kitchen” is the word that should help it. “Guests” does not help, and we keep it to see if attention can tell the difference. Each embedding has just 2 numbers, which we simply pick ourselves.

```math
\text{kitchen} = \begin{bmatrix} 2 \\ 0 \end{bmatrix} \qquad \text{guests} = \begin{bmatrix} 0 \\ 2 \end{bmatrix} \qquad \text{mouse} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}
```

In a real model, all the numbers in this lesson are found by **training**. They begin as random numbers. The model reads a huge amount of text and guesses the next word again and again, and after each guess the numbers are changed a little to make the guess better.

Here we chose them by hand, so that every sum stays easy and the result is the one a trained model should reach. The exact numbers are not important. But look at “mouse”. It is close to “guests”, because one meaning of mouse is a living being, like a guest. And it is far from “kitchen”, which is a place.

## Not every word should count the same

The embedding of “mouse” says nothing about a kitchen. So “mouse” needs a new vector, one that also carries information from the earlier words. Making this new vector is our goal. But how much should it take from each word?

Let’s start with only the two earlier words, “kitchen” and “guests”. The simplest way to mix them is a plain average, where each word counts for half.

```math
0.5 \begin{bmatrix} 2 \\ 0 \end{bmatrix} + 0.5 \begin{bmatrix} 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 0.5 \times 2 + 0.5 \times 0 \\ 0.5 \times 0 + 0.5 \times 2 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}
```

The result is exactly halfway between “kitchen” and “guests”. But “guests” tells us nothing about the mouse, and still it takes up half of the result.

“Kitchen” is the word that helps, so it should count more. Say “kitchen” counts for 0.8 and “guests” for 0.2.

```math
0.8 \begin{bmatrix} 2 \\ 0 \end{bmatrix} + 0.2 \begin{bmatrix} 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 0.8 \times 2 + 0.2 \times 0 \\ 0.8 \times 0 + 0.2 \times 2 \end{bmatrix} = \begin{bmatrix} 1.6 \\ 0.4 \end{bmatrix}
```

Now the result is close to the vector of “kitchen”, \[2, 0\].

This is a **weighted average**. You know it from your final marks, where the exam may count for 80% and the project for 20%. The numbers 0.8 and 0.2 are the weights. Each one is between 0 and 1, and together they add up to 1. In attention, they are called **attention weights**.

We could choose 0.8 and 0.2 because we already know which word helps. The model does not know it, and in another message it will be another word. So the model has to calculate the weights itself, again for every word. The rest of this lesson is about how it does that.

## First try: compare the embeddings

A word that is more useful to “mouse” should get a bigger weight. So we first need one number for each earlier word that says how useful it is to “mouse”. This number is called a **score**.

How can the model measure that? So far, all it has for each word is the embedding. So the first thing to try is to compare embeddings, and give a high score to a word that is like “mouse”. We can compare two vectors with the **dot product**. We multiply the numbers in the same positions and add the results. If two vectors have large numbers in the same positions, their dot product is large.

Let’s compare the embedding of “mouse” with the other two.

```math
\begin{aligned}
\text{mouse} \cdot \text{kitchen} &= 0 \times 2 + 1 \times 0 = 0 \\
\text{mouse} \cdot \text{guests} &= 0 \times 0 + 1 \times 2 = 2
\end{aligned}
```

“Guests” wins, and that is the wrong word. Why did this fail?

We compared what the words are. A mouse can be a living being, like a guest, so their embeddings are alike. But “mouse” does not need a word just because it is alike. It needs a word that tells us which mouse it is. “Kitchen” does that, though a kitchen is nothing like a mouse.

So what a word is looking for is different from what the word itself is, and one embedding cannot say both. That is why we need two vectors for each word, one for what it is looking for, and one that lets other words find it.

## Query and key

We use the same idea every time we search on a booking site. You type “beach, free breakfast”. Your search is not a hotel, and it does not look like one. But each hotel has its own list of tags, such as “beach”, “pool” or “free breakfast”. The site compares your search with the tags, and that is how it finds the right hotel.

In attention, every word has both:

- The **query** says what the word is looking for. It is the search.
- The **key** says what the word can be found by. It is the list of tags.

Where do these vectors come from? The embedding already holds what the model knows about a word. So we don’t need new information, we only need to bring out two different sides of it. A matrix can do that, so we multiply the word’s embedding by a matrix. A matrix takes in one vector and gives out a new one, and the numbers inside it decide what the new one looks like. In a network, such a table of trained numbers is called a **weight matrix**.

We need one for queries and one for keys. They are called the **query weight matrix**, W\_Q, and the **key weight matrix**, W\_K.

```math
W_Q = \begin{bmatrix} 0 & 1 \\ 1 & 1 \end{bmatrix} \qquad W_K = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}
```

Each matrix has 2 columns because the embedding has 2 numbers. It has 2 rows because we want 2 numbers in the query or key. Each row decides how much of each embedding number goes into one number of the result. For example, the 0 in W\_Q means that the first embedding number adds nothing to the first number of the query.

The same two matrices are used for every word. So the model does not store a special rule for “mouse”. It learns one way to turn any word into a query, and one way to turn any word into a key.

### The query of “mouse”

```math
q_{\text{mouse}} = \begin{bmatrix} 0 & 1 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \times 0 + 1 \times 1 \\ 1 \times 0 + 1 \times 1 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}
```

### The keys of all three words

“Mouse” gets a key too, because a word is also allowed to look at itself. Sometimes the most useful information is its own.

```math
\begin{aligned}
k_{\text{kitchen}} &= \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \times 2 + 0 \times 0 \\ 1 \times 2 + 2 \times 0 \end{bmatrix} = \begin{bmatrix} 4 \\ 2 \end{bmatrix} \\[6pt]
k_{\text{guests}} &= \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \times 0 + 0 \times 2 \\ 1 \times 0 + 2 \times 2 \end{bmatrix} = \begin{bmatrix} 0 \\ 4 \end{bmatrix} \\[6pt]
k_{\text{mouse}} &= \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 2 \times 0 + 0 \times 1 \\ 1 \times 0 + 2 \times 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}
\end{aligned}
```

## Scores: the query meets every key

Now we compare again, but this time the query of “mouse” meets the key of each word.

```math
\begin{aligned}
q_{\text{mouse}} \cdot k_{\text{kitchen}} &= 1 \times 4 + 1 \times 2 = 6 \\
q_{\text{mouse}} \cdot k_{\text{guests}} &= 1 \times 0 + 1 \times 4 = 4 \\
q_{\text{mouse}} \cdot k_{\text{mouse}} &= 1 \times 0 + 1 \times 2 = 2
\end{aligned}
```

“Kitchen” now has the highest score. The embeddings are the same as before. What changed is that “mouse” has a query that says what it needs, and every word has a key that it can be found by.

What do the single numbers in a query or key stand for? Nothing that we can name. Training only makes sure that a query and a key give a large dot product when the two words belong together.

## Attention weights: softmax

We have the scores, but we cannot use them as weights yet. Remember 0.8 and 0.2. They were shares, so together they made 1. Our scores are 6, 4 and 2, and in a real model a score can even be negative. So we need a way to turn any list of scores into shares.

The function that does this is called **softmax**, and it has two steps.

1. Raise e, which is about 2.718, to the power of each score. This makes every result positive, even for a negative score, and a higher score still gives a larger result.
2. Divide each result by the total. Now they add up to 1.

```math
e^{6} = 403.4 \qquad e^{4} = 54.6 \qquad e^{2} = 7.4 \qquad \text{total} = 465.4
```

```math
\text{kitchen: } \frac{403.4}{465.4} = 0.867 \qquad \text{guests: } \frac{54.6}{465.4} = 0.117 \qquad \text{mouse: } \frac{7.4}{465.4} = 0.016
```

## Scaling: keep the scores small

This works for our small scores, but look at how strongly softmax reacts. “Kitchen” is only 2 points ahead of “guests”, and already its share is about 7 times as big. If it were 20 points ahead, “kitchen” would get almost everything.

In a real model, such large scores do happen. A dot product adds one product for each position. Our query has 2 numbers, so we add 2 products. In the 2017 transformer each query had 64 numbers, so it added 64 products. The more products we add, the larger the scores can become.

When one word gets almost everything, the other words cannot add anything. Training becomes hard as well. It works through small changes in the matrices, and now a small change hardly changes the weights. So we have to make the scores smaller before softmax.

But how much smaller? In a real model some of the products are positive and some are negative, so they partly cancel each other. That is why the typical size of a score grows with the square root of how many products we add, and not with the number itself. With 64 positions it is about 8 times as large, not 64 times.

So we divide every score by the square root of the number of positions in the key. This number of positions is called **d\_k**. In our example d\_k is 2, and the square root of 2 is about 1.414.

```math
\frac{6}{1.414} = 4.243 \qquad \frac{4}{1.414} = 2.828 \qquad \frac{2}{1.414} = 1.414
```

Now softmax gives us the attention weights we were looking for.

```math
e^{4.243} = 69.6 \qquad e^{2.828} = 16.9 \qquad e^{1.414} = 4.1 \qquad \text{total} = 90.6
```

```math
\text{kitchen: } \frac{69.6}{90.6} = 0.768 \qquad \text{guests: } \frac{16.9}{90.6} = 0.187 \qquad \text{mouse: } \frac{4.1}{90.6} = 0.045
```

So “mouse” gives about 77% of its attention to “kitchen”. “Kitchen” still wins, but the other words keep a little more than before. This time the weights came out of the queries and keys. We picked our matrices by hand, but a real model finds them in training, so nobody has to tell it which word helps.

## Value: what a word hands over

Now we have the weights, so we can go back to the weighted average. But an average of what? With 0.8 and 0.2 we mixed the embeddings, because we had nothing else. But an embedding holds everything about a word, and “mouse” needs only the part that helps it.

Go back to the booking site. The tags helped you find the hotel. But after you click, you don’t want the tags. You want the page with the rooms, prices and photos.

In the same way, a key only helps a word to be found. So every word gets a third vector, the **value**, which holds the information it hands over. It comes from a third matrix, the **value weight matrix**, W\_V. It is made in the same way as the other two, and training finds its numbers too.

```math
W_V = \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix}
```

```math
\begin{aligned}
v_{\text{kitchen}} &= \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix} \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \times 2 + 2 \times 0 \\ 3 \times 2 + 1 \times 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 6 \end{bmatrix} \\[6pt]
v_{\text{guests}} &= \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix} \begin{bmatrix} 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 1 \times 0 + 2 \times 2 \\ 3 \times 0 + 1 \times 2 \end{bmatrix} = \begin{bmatrix} 4 \\ 2 \end{bmatrix} \\[6pt]
v_{\text{mouse}} &= \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 \times 0 + 2 \times 1 \\ 3 \times 0 + 1 \times 1 \end{bmatrix} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}
\end{aligned}
```

## The output: a weighted average of the values

The last step is the weighted average we wanted at the start. We multiply each value by its attention weight and add the three results.

```math
\begin{aligned}
\text{output}_{\text{mouse}} &= 0.768 \begin{bmatrix} 2 \\ 6 \end{bmatrix} + 0.187 \begin{bmatrix} 4 \\ 2 \end{bmatrix} + 0.045 \begin{bmatrix} 2 \\ 1 \end{bmatrix} \\[6pt]
&= \begin{bmatrix} 1.536 + 0.748 + 0.090 \\ 4.608 + 0.374 + 0.045 \end{bmatrix} = \begin{bmatrix} 2.37 \\ 5.03 \end{bmatrix}
\end{aligned}
```

The output \[2.37, 5.03\] is close to the value of “kitchen”, \[2, 6\]. This is what looking back has given us. The embedding of “mouse” knew nothing about any kitchen. Its new vector is made mostly from “kitchen”, so the next part of the model can use what was found there. In the next lesson, this output is added back to the embedding of “mouse”, so that the word keeps its own meaning as well.

![Most of the new vector of mouse comes from the value of kitchen](images/new-vector-of-mouse.jpg)

Query\
Key\
Score\
Weight\
Value\
Output\
mouse · \[1, 1\]\
kitchen · \[4, 2\] · 6 · 0.768 · \[2, 6\]\
guests · \[0, 4\] · 4 · 0.187 · \[4, 2\]\
mouse · \[0, 2\] · 2 · 0.045 · \[2, 1\]\
mouse · \[2.37, 5.03\]\
Scores are divided by 1.414 and passed through softmax to give the weights.

## Back to our question: which mouse?

Now take the second message, “The computer for guests has a mouse”. We keep the same three matrices. The embedding of “mouse” is the same too, so its query is still \[1, 1\]. The only new word is “computer”, in the place of “kitchen”. We give it the embedding \[0, 3\], which is also close to “mouse”, because the other meaning of mouse is a device. Then we calculate its key and value.

```math
k_{\text{computer}} = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 3 \end{bmatrix} = \begin{bmatrix} 2 \times 0 + 0 \times 3 \\ 1 \times 0 + 2 \times 3 \end{bmatrix} = \begin{bmatrix} 0 \\ 6 \end{bmatrix}
```

```math
v_{\text{computer}} = \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix} \begin{bmatrix} 0 \\ 3 \end{bmatrix} = \begin{bmatrix} 1 \times 0 + 2 \times 3 \\ 3 \times 0 + 1 \times 3 \end{bmatrix} = \begin{bmatrix} 6 \\ 3 \end{bmatrix}
```

```math
q_{\text{mouse}} \cdot k_{\text{computer}} = 1 \times 0 + 1 \times 6 = 6
```

“Computer” gets the same score that “kitchen” had. So the three scores are again 6, 4 and 2, and the attention weights are again 0.768, 0.187 and 0.045. But “computer” hands over a different value.

```math
\begin{aligned}
\text{output}_{\text{mouse}} &= 0.768 \begin{bmatrix} 6 \\ 3 \end{bmatrix} + 0.187 \begin{bmatrix} 4 \\ 2 \end{bmatrix} + 0.045 \begin{bmatrix} 2 \\ 1 \end{bmatrix} \\[6pt]
&= \begin{bmatrix} 4.608 + 0.748 + 0.090 \\ 2.304 + 0.374 + 0.045 \end{bmatrix} = \begin{bmatrix} 5.45 \\ 2.72 \end{bmatrix}
\end{aligned}
```

![The same word mouse gets a different new vector in each message](images/two-new-vectors.jpg)

“Mouse” started with the same embedding in both messages. After looking back, it has two different vectors, one made mostly from “kitchen” and one made mostly from “computer”. That is how the model can tell the animal from the device.

## Every word does this

We followed only “mouse”, but “kitchen” and “guests” also have queries. Each word gets its own attention weights and its own new vector. The queries, keys and values all come from the same message, and that is what makes it **self-attention**.

There is one rule. A language model writes one word after another, so when it is at “guests”, the word “mouse” does not exist yet. Each word may look only at itself and the words before it. The scores of later words are set to minus infinity before softmax, which makes their weights exactly 0. This is called the **causal mask**.

Here are the attention weights for our three words. Each row is the word that is looking, and each row adds up to 1.

| Word that looks | kitchen | guests | mouse |
| --- | --- | --- | --- |
| kitchen | 1.000 | 0 | 0 |
| guests | 0.944 | 0.056 | 0 |
| mouse | 0.768 | 0.187 | 0.045 |

“Kitchen” is the first of our words, so it can look only at itself.

The query of “guests” is \[2, 2\], so its score is 12 for “kitchen” and 8 for itself. That is why “kitchen” gets most of its attention. We chose our matrices only to make the last word work, so don’t look for a meaning in this row.

Now we can go back to the three problems of the RNN.

1. **Nothing is lost from a crowded card.** Every word keeps its own key and value.
2. **Nothing is chosen too early.** “Mouse” looks for what it needs only when we reach it.
3. **The words no longer wait in a line.** No row here needs the result of another row. So when the whole message is already there, a GPU can calculate all the rows together.

## The attention formula

All the steps fit in one line. This is the formula from the 2017 paper:

```math
\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{Q K^T}{\sqrt{d_k}} \right) V
```

| Part | What it is | In our example |
| --- | --- | --- |
| Q, K and V | The queries, keys and values of all the words, one word in each row | 3 rows and 2 columns each |
| Q K^T | Every query compared with every key | The scores 6, 4 and 2 are its last row |
| √d\_k | The scaling | 1.414 |
| softmax | Scores become attention weights, one row at a time | 0.768, 0.187 and 0.045 |
| softmax(…) × V | The weighted average of the values | \[2.37, 5.03\] for “mouse” |

We wrote each vector as a column, and the formula puts each one in a row. The small T means that K is turned on its side, so that each query can meet each key. The numbers are the same either way. The causal mask is not shown in the formula, but it is applied just before softmax.

## What attention still cannot do

1. **It does not know the order of the earlier words.** Swap “kitchen” and “guests”, and “mouse” gets exactly the same output, because the same keys and values are still there. The causal mask hides later words, but it does not say which earlier word came first. But “the cat chased the mouse” and “the mouse chased the cat” don’t mean the same.
2. **It looks for one kind of thing at a time.** “Mouse” has one query. It may also need to know whose mouse it is and what it is doing, and a single set of weights has to share itself between all of these.
3. **It gets expensive for long messages.** Every word is compared with itself and all the words before it. Our 3 words need 1 + 2 + 3 = 6 comparisons. A message of 1,000 words needs 500,500.

The next lesson fixes the first two, when we build a full transformer. The third one stays with us for the whole course, and much of inference engineering is about paying less for it.

## Try it in PyTorch

This code does the whole calculation for our three words. Paste it into a Google Colab cell. It does not need a GPU.

```python
import torch

# One word per row: kitchen, guests, mouse
x = torch.tensor([[2., 0.], [0., 2.], [0., 1.]])

W_Q = torch.tensor([[0., 1.], [1., 1.]])
W_K = torch.tensor([[2., 0.], [1., 2.]])
W_V = torch.tensor([[1., 2.], [3., 1.]])

# Words are in rows, so the matrices are turned on their side with .T
Q = x @ W_Q.T
K = x @ W_K.T
V = x @ W_V.T

scores = Q @ K.T / 2 ** 0.5

# Hide the words that come later
later = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(later, float("-inf"))

weights = torch.softmax(scores, dim=-1)
output = weights @ V

print(weights)
print(output)
```

It prints:

```
tensor([[1.0000, 0.0000, 0.0000],
        [0.9442, 0.0558, 0.0000],
        [0.7679, 0.1867, 0.0454]])
tensor([[2.0000, 6.0000],
        [2.1116, 5.7768],
        [2.3734, 5.0263]])
```

The last row of each result belongs to “mouse”, and it matches what we worked out by hand.

**Now change it:**

1. Replace “kitchen” with “computer” by changing `[2., 0.]` in `x` to `[0., 3.]`. Before you run it, say what will change in the last row of each result, and what will stay the same.
2. Go back to “kitchen”, and swap the rows of “kitchen” and “guests” in `x`. Check that the output for the last word stays the same. The other two rows change, because the mask now hides different words from them.
3. Remove the division by `2 ** 0.5`. See how much more of the attention goes to “kitchen”.

## Check yourself

**1. Why can’t we compare the embeddings directly?**

An embedding says what a word is, not what it looks for. In our example, comparing embeddings made “mouse” choose “guests”. A separate query lets “mouse” ask for what it needs, and a separate key lets “kitchen” be found.

**2. A word has a very high attention weight. Does its key go into the output?**

No. The key is used only to calculate the score. What goes into the output is the word’s value, multiplied by its attention weight.

**3. The message grows from 3 words to 300. Do W\_Q, W\_K and W\_V get bigger?**

No. The same three matrices are used for every word, so their size depends only on the size of the vectors. What grows is the number of queries, keys, values and comparisons.

**4. When the guest’s message gets one more word, do the keys and values of the earlier words change?**

Not in our example. Each key and value is made from that word’s own embedding, and earlier words never look at later ones. So they can be saved and used again. Module 3 builds on this idea, which is called the KV cache.

**5. Could we give an RNN a much bigger hidden state and skip attention?**

It would forget less, but the size would still be fixed, so a longer message could fill it again. It would still have to choose what to keep before seeing the last word. And the words would still be read one by one.

## Key takeaways

- A fixed window cuts off the earlier words. An RNN or LSTM squeezes them into a memory of fixed size and reads them one by one.
- An embedding is the same in every message. Attention lets a word look back at the earlier words, so its vector fits this message.
- The query says what a word looks for, the key says what it can be found by, and the value is what it hands over.
- A score is the dot product of a query and a key. Scaling keeps the scores from growing too large, and softmax turns them into attention weights.
- The output is the weighted average of the values, so it carries information from the words that matter.
- The causal mask stops a word from looking at later words.
- Attention alone does not know the order of the earlier words, and its cost grows quickly with the length of the message.
