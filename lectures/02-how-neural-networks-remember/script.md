# Lecture 2 video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. The problem

Listen to this short story. Emma left a tub of ice cream on the kitchen table and went out to buy milk. She met an old friend on the way, and they talked for an hour. When she came home, it had... what? You probably said melted, and you could say it because you remembered the ice cream from the very start. For a long time that was hard for a machine. This lesson is about how neural networks got a memory, why that memory fades, and what was done to protect it.

*On the board: Emma’s story drawn as it is told, with the ice cream on a table, the milk, two friends talking and a clock. Then “it had \_\_\_\_”, the word “melted”, and an arrow from it back to the ice cream. Last, the three questions of the lesson: how memory is added, why it fades, how it is protected.*

## 2. From rules to learning

Generative AI is AI that produces new content, such as text, images or sound. One of the earliest chatbots was ELIZA, built by Joseph Weizenbaum at MIT in 1966. It matched patterns in what you typed and answered with prepared phrases. Neural networks took a different path and learned from examples. But if a network is going to write a sentence, it has to know what it has already written, and an ordinary neural network cannot do that.

*On the board: “Generative AI” with arrows to text, an image and a sound wave. Then ELIZA (1966) as a chat bubble matched to a prepared reply from a rule book. Beside it, a small neural network learning from a stack of examples. Last, a half-written sentence and the question “what have I written so far?”.*

## 3. Why ordinary networks struggle

An ordinary network is called a feedforward network, because information goes one way, from input to output, and nothing is kept for the next input. Show it a photo and it can say cat. The next photo starts from zero, and that is fine because the two have nothing to do with each other. A sentence is different, because the order carries the meaning. The dog chased the cat, and the cat chased the dog, use exactly the same words, but they are two different events. If you feed a feedforward network one word at a time, it has forgotten the dog by the time it reaches chased. If you feed it the whole sentence at once, you have to fix the number of input slots in advance, and real sentences can have three words or forty.

*On the board: the feedforward network drawn as input, layers and output with one-way arrows. A photo goes in and “cat” comes out, then a second photo starts from an empty network. Next, a dog chasing a cat and a cat chasing a dog, each with its sentence. Then the two problems: words going in one at a time while “dog” disappears, and a row of fixed slots with words left over.*

## 4. How an RNN remembers

The recurrent neural network, or RNN, was built for this. The basic version we use here was published by Jeff Elman in 1990. An RNN reads one item at a time, and after each one it updates something called the hidden state. The hidden state is a list of numbers that holds the network’s summary of everything it has read so far. Think of a small notepad that gets rewritten after every word. Let us give it the words, the sky is. It reads “the” and writes its first note. Then it reads “sky”, combines it with that note, and writes a new one. Then it reads “is” and does the same again. Now the notepad carries something of all three words, and the network can guess that the next word is blue. The same network is used at every step, with the same learned settings, and that is why it can read a sentence of any length.

*On the board: the RNN drawn as one box with an arrow that loops back to itself, marked “hidden state”, with a notepad beside it. Then the loop is unrolled into three boxes for “the”, “sky” and “is”. Each word goes in as it is spoken, the note changes, and the hidden state arrow passes it on. “Blue” comes out at the end, and “same network, same settings” is written under the boxes.*

## 5. The share price

This works for anything that comes in order. Suppose a share closes at 100 rupees, then 104, then 108. A network that sees only 108 cannot tell whether the price is going up or down. An RNN that has read all three can carry the upward movement in its hidden state and use it to estimate the next price. It can still be wrong, because share prices also react to news.

*On the board: 108 alone with an up arrow, a down arrow and a question mark. Then a small graph with 100, 104 and 108 plotted one by one, each feeding an RNN box. A dotted line goes on to an estimate, and a newspaper marked “news” pushes the price another way.*

## 6. The bottleneck

So where does the basic RNN struggle? The notepad never gets any bigger. It has the same number of slots after five words as it has after five hundred, and the whole page is rewritten at every step. Think of the memory as a glass that is always full. At the start it is full of orange juice, and the juice is the first clue in Emma’s story, the ice cream. Now a new word arrives. To make room for it, you pour out half the glass and top it up with water. The juice is weaker, but you can still taste it. Another word arrives, so you pour out half again and add more water. After a few more words the glass is nearly all water. Nobody threw the juice away in one go, but every new word made it weaker. The same thing can happen in Emma’s story. After the ice cream came the milk, the friend and an hour of talk, and by the last sentence so little of the ice cream may be left in memory that the network has no good reason to say melted. A real RNN learns how much to keep, so it does not always lose exactly half, but early words can fade in the same way. This is the bottleneck of a basic RNN.

*On the board: the same small notepad after 5 words and after 500 words. Then a full glass of juice marked “ice cream”. Half is poured out and water is added as each new part of the story arrives (milk, friend, an hour of talk), and the glass gets paler each time. At the end, “it had \_\_\_\_” with a question mark, and the label “bottleneck”.*

## 7. Vanishing gradients

There is a second problem, and it happens during training, while the network is still learning. A network has a large number of settings that decide what answer it gives. When the answer is wrong, each setting needs to know whether to go up or down, and by how much. That feedback is called the gradient. Think of a cook whose soup tastes wrong. Someone tastes it and says, much less salt and a little more pepper. Now the cook knows what to change, and by how much. The gradient does the same job for the settings of a network. In Emma’s story, the wrong answer would come at the last word, and the clue that mattered, the ice cream, was at the start. So the feedback has to travel back through every step in between, and it can get weaker at each step, like the juice in the glass. By the time it reaches the ice cream there is almost nothing left, and the network hardly learns that the ice cream mattered. This is called the vanishing gradient problem. So the bottleneck limits what the network can hold while it reads, and the vanishing gradient limits what it can learn from its mistakes.

*On the board: a network with small dials for its settings and up and down arrows beside them, marked “gradient”. Then a cook, a soup pot and a taster saying “less salt, more pepper”. Next, the unrolled RNN with Emma’s story, and a red feedback arrow going back from the last word, thinner at each step until it almost disappears at the ice cream. Last, the two problems side by side: “bottleneck: what it can hold” and “vanishing gradient: what it can learn”.*

## 8. LSTM and its gates

In 1997, Sepp Hochreiter and Jürgen Schmidhuber introduced a network designed to deal with this. It is called Long Short-Term Memory, or LSTM. Remember the small notepad that gets rewritten after every word. An LSTM still has that notepad, but beside it there is a notebook for things worth remembering longer. The proper name for this notebook is the cell state. At every word, the network makes three decisions about the notebook, and the part that makes each decision is called a gate. The input gate asks, is this worth writing down? The forget gate, which was added in 2000, asks, is there anything I should cross out? The output gate asks, what do I need from the notebook right now? Now follow Emma’s story. The ice cream appears, and the input gate writes it down. Then the milk appears and gets written down too. When Emma stops to talk to her friend, the milk no longer matters, so the forget gate crosses it out, but the ice cream stays. At the end, when we need the last word, the output gate brings out the ice cream, and melted is an easy guess. A real gate can also say partly, instead of just yes or no, and the network learns to make these decisions from examples.

*On the board: the LSTM drawn step by step. First the notepad line marked “hidden state”, then the notebook line above it marked “cell state”. Each gate is drawn between them as the voice names it. Then Emma’s story runs through the drawing: “ice cream” is written on the notebook, “milk” is written and crossed out, and “ice cream” comes out through the output gate.*

## 9. Why gates help training

The gates help with training too. If almost nothing is crossed out and very little is added, the notebook passes to the next step nearly unchanged. The feedback can travel back through the notebook without getting much weaker, so the network can learn from words that are far apart.

*On the board: the LSTM drawing repeated for several steps in a row, joined by the notebook line. The red feedback arrow travels back along that line and stays thick all the way to the ice cream. The thin arrow of the basic RNN is drawn below it to compare.*

## 10. GRU

In 2014, Kyunghyun Cho and his colleagues introduced a simpler design called the Gated Recurrent Unit, or GRU. It has no second notebook, only the notepad, and it uses two gates to look after it. The update gate decides how much of the old notes to keep and how much to replace. The reset gate lets the network ignore old notes that no longer matter, for example when a paragraph changes subject. A GRU has fewer settings to learn than an LSTM of the same size, so it is lighter to train. Neither one is always more accurate, so people often try both.

*On the board: the GRU drawn step by step in the same style as the LSTM. First the single notepad line marked “hidden state”, with no notebook line above it. Then the update gate, mixing old notes with the new note. Then the reset gate, shown blocking old notes when a paragraph changes subject. Last, the basic RNN, LSTM and GRU side by side with 0, 3 and 2 gates.*

## 11. What comes next

Gates choose better what to keep, but the memory still has a fixed size, and in a very long text details can still be lost. So why should a network depend on one summary at all, when it could look back at all the words and pick the ones it needs? That idea is called attention, and in 2017 it became the heart of the Transformer, the kind of network behind ChatGPT.

*On the board: a long text being squeezed into one small notebook, with some words falling out. Then Emma’s story again, with a line from the blank to every sketch and the thickest line to the ice cream, marked “attention”. Last, an arrow to a box marked “Transformer, 2017” and on to a chat bubble marked “ChatGPT”.*
