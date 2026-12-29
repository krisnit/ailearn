# Lecture 2: How Neural Networks Remember (RNN, LSTM and GRU)

[Watch the video](video.mp4) (8 min 34 s) · [Read the video script](script.md)

A **recurrent neural network (RNN)** is a neural network that reads a sequence step by step and carries a memory between steps. For example, it can read a sentence word by word and use the earlier words to guess the next one. This lesson explains why that memory was needed, why it fades, and how LSTMs and GRUs protect it.

## How generative AI reached RNNs

**Generative AI** is AI that produces new content, such as text, images or sound. A chatbot that writes you a reply is one example.

Early chatbots did not learn from data. ELIZA was built in 1966 by Joseph Weizenbaum at MIT. It matched patterns in what a person typed and replied with prepared phrases, so it could only handle what its rules covered.

Neural networks replaced hand-written rules with learning from examples. To generate text, though, a network has to remember what it has already read or written. In 1986 Michael Jordan described an early network that fed its own output back in as a kind of memory. In 1990 Jeff Elman published a simpler version that carried forward its internal summary instead. Elman’s design is the basic RNN explained in this lesson.

![Each step changed how a machine remembers](images/timeline.png)

## Why ordinary neural networks struggle with sequences

A **feedforward neural network** passes information in one direction, from input to output, and keeps nothing for the next input. For example, it can look at one photo and answer “cat”. The next photo starts from zero, and that is fine because the two photos are unrelated.

A **sequence** is data in which the order carries meaning. Sentences, daily stock prices and music are all sequences. “The dog chased the cat” and “The cat chased the dog” contain the same words but describe different events.

There are two ways to give a sentence to a feedforward network, and each has a problem.

- **One word at a time.** The network has no memory, so it has forgotten “dog” by the time it reads “chased”.
- **The whole sentence at once.** The order is kept, but the number of input slots must be fixed in advance. Real sentences can be 3 words long or 40.

## How an RNN remembers

An RNN reads one item at a time and keeps a **hidden state**. The hidden state is a list of numbers that holds the network’s summary of what it has read so far. It works like a small notepad that is rewritten after every word.

At each step the RNN does three things.

1. It takes the current item, such as the word “sky”.
2. It combines that item with the hidden state from the previous step.
3. It writes a new hidden state and passes it to the next step. It can also give an output, such as a guess at the next word.

![The hidden state carries earlier words forward](images/rnn-steps.png)

The words in the boxes show what the memory is about. The real hidden state is a list of numbers and does not store the words themselves.

The **weights** of a network are the numbers it adjusts during training, and they decide how it combines its inputs. An RNN uses the same weights at every step, so it can read a sentence of any length. The word *recurrent* means “happening again” and refers to this repeated step.

**Time-series prediction** means using past values, recorded in time order, to estimate the next one. Suppose a share closes at ₹100, ₹104 and ₹108 on three days. A network that sees only ₹108 cannot tell whether the price is rising or falling. An RNN that has read all three prices can carry the upward movement in its hidden state and use it in its estimate. The estimate can still be wrong, because share prices also react to news that past prices do not contain.

## Why a basic RNN forgets

The hidden state has a fixed size, such as 256 numbers. It stays that size whether the network has read 5 words or 500. A basic RNN also rewrites the whole hidden state at every step. New words keep mixing into the same limited space, so details from early words become fainter. This is the **bottleneck** your lecture summary describes.

Think of the memory as a glass that is always full. It starts full of orange juice, which stands for the first words. Each time a new word arrives, you pour out half the glass and top it up with water to make room.

| New words so far | Juice left in the glass |
| --- | --- |
| None | Full glass of juice |
| 1 | One half |
| 2 | One quarter |
| 3 | One eighth |
| 4 | One sixteenth, nearly all water |

The juice was never thrown away in one go, but every new word made it weaker. A real RNN learns how much to keep, so it does not always lose exactly half. Early words can still fade in the same way.

This matters when an early word decides a much later one. Read this short story.

> Emma left a tub of ice cream on the kitchen table and went out to buy milk. She met an old friend on the way, and they talked for an hour. When she came home, it had \_\_\_\_.

The words “ice cream” near the start make “melted” the likely answer. If the hidden state has lost them, the network has no good reason to choose “melted”.

### Vanishing gradients

Training has a related problem. A **gradient** is the feedback a network gets after a mistake. It tells each weight whether to go up or down, and by how much. It works like a taster who tells a cook “much less salt and a little more pepper”, so the cook knows what to change. In the story above, a wrong guess at the end should teach the network to hold on to “ice cream”.

To do that, the feedback signal must travel back through every step to the start of the story. At each step it is multiplied by a number that shows how strongly one hidden state affected the next. When those numbers are mostly smaller than 1, the signal shrinks again and again, as the juice did in the glass. This is the **vanishing gradient** problem. The early words receive almost no signal, so the network finds it very hard to learn that they mattered.

The opposite can also happen. When the numbers are mostly larger than 1, the signal grows out of control, and this is called an exploding gradient.

The bottleneck and the vanishing gradient are different problems. The bottleneck is about what the network can hold while it reads. The vanishing gradient is about what it can learn during training.

## How LSTMs and GRUs protect memory

A **gate** is a small part of the network that decides what to keep, what to add or what to use. Its answer can be yes, no or partly, and it learns to decide from examples. A basic RNN rewrites its whole notepad at every step. Gates let the network change some parts and leave the rest alone.

### LSTM

A **Long Short-Term Memory (LSTM)** network is an RNN with a separate long-term memory, called the **cell state**, and gates that control it. Think of the hidden state as the small notepad that is rewritten after every word. The cell state is a notebook kept beside it, for things worth remembering longer. Sepp Hochreiter and Jürgen Schmidhuber introduced it in 1997. Felix Gers and colleagues added the forget gate in 2000.

![Three gates look after the notebook](images/lstm.png)

The forget gate and the input gate change the notebook. The output gate brings what is needed now from the notebook to the notepad.

| LSTM gate | Question it answers | In the ice cream story |
| --- | --- | --- |
| Forget gate | Is there anything in the notebook to cross out? | Drop the milk once it stops mattering |
| Input gate | Is this worth writing in the notebook? | Store “ice cream” when it appears |
| Output gate | What do I need from the notebook right now? | Bring out “ice cream” when the last word is needed |

The table describes the gates in human terms. In a real LSTM they work on numbers. At every step, each gate works out how much to erase, store or use, with weights it learned in training.

Gates also help with vanishing gradients. An LSTM updates its cell state by keeping part of the old value and adding something new to it. If the forget gate keeps nearly everything and the input gate adds little, the cell state passes to the next step almost unchanged. The training signal can travel back along that path without shrinking much, so the network can learn from words that are far apart.

### GRU

A **Gated Recurrent Unit (GRU)** is a simpler gated RNN, introduced by Kyunghyun Cho and colleagues in 2014. It has no separate cell state and uses two gates.

- **Update gate.** It decides how much of the old memory to carry forward and how much to replace with new information.
- **Reset gate.** It lets the network ignore old memory that no longer matters. For example, when a paragraph changes subject, the new words can be read fresh.

![A GRU looks after one notepad with two gates](images/gru.png)

The GRU writes a new note from the new word and the old notes that the reset gate lets through. The update gate then decides how much of that new note goes into the notepad.

|  | Basic RNN | LSTM | GRU |
| --- | --- | --- | --- |
| Memory | Hidden state | Hidden state and cell state | Hidden state |
| Gates | None | 3 | 2 |
| Remembers over long sequences | Poorly | Much better | Much better |
| Number of weights, for a hidden state of the same size | Fewest | Most | In between |

Each gate needs its own weights, which is why the LSTM has the most. A GRU is therefore lighter to train. Neither is always more accurate, so people often try both.

### What gates did not solve

LSTMs and GRUs choose better what to keep, but their memory still has a fixed size. Details can still be lost in a very long text. In 2014, Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio proposed a different answer for translation. Their network could look back at all the input words and pick the relevant ones, instead of relying on one summary. This idea is called **attention**. In 2017 Google researchers built a new kind of network around attention, called the Transformer, which does not read step by step as an RNN does.

## Check your understanding

1. A network must decide whether a single photo shows a cat. Does it need an RNN?
2. In the glass of juice, what do the juice, the water and the size of the glass stand for?
3. A friend says, “An LSTM never forgets anything.” What is wrong with this?

**Answers**

1. No. One photo has no earlier step to remember, so a network without memory can do the job.
2. The juice is the early words and the water is the new words. The glass is the hidden state, which never gets bigger, so new words weaken the old ones.
3. An LSTM forgets on purpose. Its forget gate erases what seems unhelpful, and its memory still has a fixed size.

## Key takeaways

- A feedforward network keeps nothing from one input to the next, so it handles sequences poorly.
- An RNN reads step by step and carries a hidden state, which is its summary of what came before.
- A basic RNN rewrites a fixed-size memory at every step, so early details fade in long sequences.
- Vanishing gradients make it very hard for a basic RNN to learn links between words that are far apart.
- An LSTM uses three gates and a cell state to choose what to forget, store and use.
- A GRU does a similar job with two gates and no separate cell state.
- Gated memory is still limited in size, and attention was the next step.

## Sources

- [History of generative AI](https://techtarget.com/searchenterpriseai/tip/History-of-generative-AI-innovations-spans-9-decades), TechTarget (ELIZA, Transformer, ChatGPT)
- [A Critical Review of Recurrent Neural Networks for Sequence Learning](https://arxiv.org/pdf/1506.00019) (feedforward limits, Jordan, Elman, vanishing gradients, LSTM gates)
- [Simple recurrent networks](https://web.stanford.edu/group/pdplab/pdphandbookV3/handbookch8.html), Stanford PDP Handbook (how the hidden state is carried forward)
- [RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078v3), Cho and colleagues, 2014 (the paper behind the GRU)
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473), Bahdanau, Cho and Bengio, 2014 (attention)
