# Code an RNN from Scratch: video script

The narration of [the video](video.mp4), with the code typed in each part and a note on what else the screen shows.

## 1. Code an RNN from Scratch

Hello. In this video, we will write the code for our encoder and decoder from scratch, in Google Colab. By the end, our code will read ice melts and answer in French.

*On the screen: Only the title, "Code an RNN from Scratch".*

## 2. The library

```python
import torch
import torch.nn as nn
```

We will use PyTorch, a Python library for building neural networks. We import torch, and we import its nn module, which has the parts for a network.

PyTorch also has a ready-made RNN that we could use in one line. But then we wouldn't see what happens inside it. So we will write every step ourselves.

*On the screen: Cell 1 is typed. Below it, "ready-made: nn.RNN(2, 2)" and "our way: write every step ourselves".*

## 3. Giving every word a number

```python
english = {"ice": 0, "melts": 1}
french = {"START": 0, "la": 1, "glace": 2, "fond": 3, "END": 4}
french_words = list(french)
```

A network works with numbers, so we give every word a number. In English, ice is 0 and melts is 1. The French side has our three words, and also START and END. The decoder begins with START, and it stops when it chooses END.

The decoder will give us a number, and we need to turn that back into a word. So we also keep the French words in a list, in the same order.

*On the screen: Cell 2 is typed. START and END are ringed. Below, each number from 0 to 4 points to its French word.*

## 4. The encoder's weights

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.W_h = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.W_x = nn.Parameter(torch.randn(hidden_size, embed_size))
        self.b = nn.Parameter(torch.zeros(hidden_size))
```

Now the encoder. We write it as a class, and we build it on nn.Module. That way, PyTorch keeps track of all the weights inside it, and we will need that for training. The super line starts up that PyTorch part before we add anything of our own.

The init function creates the weights. It takes three sizes, which are the number of words, the size of an embedding, and the size of the hidden state.

First comes the embedding table. It has one row for every word. We give it the number of a word, and it gives us that row, which is the embedding. In the earlier videos, we did this with a one-hot vector. The table gives the same result without writing all those zeros. PyTorch fills it with random numbers for us.

Next is W h, the recurrent weight matrix. It works on the previous hidden state, so it is 2 by 2 in our network. After that is W x, which works on the embedding. Its rows match the hidden state and its columns match the embedding, so the two sizes can even be different.

We fill these two with random numbers as well, because the network has not learned anything yet. nn.Parameter tells PyTorch that these are weights, so training is allowed to change them. The last one is the bias, and it starts at zero.

*On the screen: The class and its init function in cell 3. The line being explained is highlighted, with its size beside it. Below the code, the embedding table, W_h, W_x and b are drawn with their values.*

## 5. The encoder reads the sentence

```python
    def forward(self, tokens):
        h = torch.zeros(self.hidden_size)
        for token in tokens:
            x = self.embedding(token)
            h = torch.tanh(self.W_h @ h + self.W_x @ x + self.b)
        return h
```

The forward function is where the encoder reads the sentence. The hidden state starts with zeros, because nothing has been read yet. Then we go through the words in a loop, and for each word we get its embedding.

The next line is the most important one in this video. It is the hidden state formula, written in Python. The at sign means matrix multiplication. W h is multiplied by the previous hidden state, W x is multiplied by the embedding, and the bias is added. Then tanh keeps every number between minus 1 and 1.

Notice that we save the result in h again. So when the next word comes in, h already carries the words before it. When the loop ends, we return h, and that is the context vector.

*On the screen: The forward function in cell 3. The formula hₜ = tanh(W_h hₜ₋₁ + W_x xₜ + b) is written beside it, and each part of the code is underlined in the same colour. Below, h0, h1 and h2 are joined by ice and melts, and h2 is the context vector.*

## 6. Running the encoder

```python
torch.manual_seed(42)
encoder = Encoder(vocab_size=2, embed_size=2, hidden_size=2)

tokens = torch.tensor([english["ice"], english["melts"]])
with torch.no_grad():
    context = encoder(tokens)
print(context)
```

Let's run it. We set a seed first. If you run the cells once, from top to bottom, you will get the same random numbers as I do. Then we create the encoder. There are two English words, and we use 2 for the other two sizes as well.

We turn ice melts into its two numbers and put them in a tensor, which is how PyTorch stores numbers. Then we call the encoder with it, and PyTorch runs our forward function. The no grad line tells PyTorch that we are not training now. And here is our context vector. The decoder will get only these two numbers.

*On the screen: Cell 4 is typed and run. Output: tensor([-0.0922, 0.5001]). Below, ice melts goes to [0, 1], then to the encoder, then to the context vector.*

## 7. The decoder's weights

```python
class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.W_h = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.W_x = nn.Parameter(torch.randn(hidden_size, embed_size))
        self.b = nn.Parameter(torch.zeros(hidden_size))
        self.W_out = nn.Parameter(torch.randn(vocab_size, hidden_size))
        self.b_out = nn.Parameter(torch.zeros(vocab_size))
```

The decoder is also an RNN, so it starts just like the encoder. It has an embedding table, W h, W x and a bias, and all of them are its own.

The new part is at the end. The decoder has to choose a word, so it needs one logit for every word in the French list. The output weight matrix, W out, gives us those logits. There are five words in the list, so it has five rows. Its two columns match the hidden state. It also has a bias of its own.

*On the screen: The class and its init function in cell 5, with the sizes beside the lines. Below, W_out with one row for every French word, times the hidden state, gives five logits.*

## 8. One time step of the decoder

```python
    def forward(self, token, h):
        x = self.embedding(token)
        h = torch.tanh(self.W_h @ h + self.W_x @ x + self.b)
        logits = self.W_out @ h + self.b_out
        return logits, h
```

The encoder had a loop in its forward function, because it had the whole sentence from the beginning. The decoder doesn't. Its next input is the word that it has not chosen yet. So this function does only one time step.

It takes one word and the previous hidden state. The line for the hidden state is the same as in the encoder. Then W out turns the new hidden state into logits. We return both of them. We use the logits to choose a word, and the next time step needs h.

*On the screen: The forward function in cell 5. Below, the logits are used to choose a word, and h goes to the next time step.*

## 9. Running one time step

```python
decoder = Decoder(vocab_size=5, embed_size=2, hidden_size=2)
start = torch.tensor(french["START"])
with torch.no_grad():
    logits, s1 = decoder(start, context)
print(logits)
print(torch.softmax(logits, dim=0))
```

Let's try one time step. The first input is START, and the hidden state is the context vector from the encoder. This is the place where the two networks are connected. We get back the logits and the first hidden state of the decoder, s1.

There are five logits, and softmax turns them into probabilities. The highest one is 0.37, and it is for fond. So the network wants to start with fond, but it is not very sure.

*On the screen: Cell 6 is typed and run. Both outputs appear. Below the five probabilities, a bar for each word, with fond the highest at 0.37.*

## 10. The translate function

```python
def translate(sentence, max_words=8):
    tokens = torch.tensor([english[word] for word in sentence.split()])
    output = []
    with torch.no_grad():
        h = encoder(tokens)
        token = torch.tensor(french["START"])
        while len(output) < max_words:
            logits, h = decoder(token, h)
            token = logits.argmax()
            word = french_words[token]
            if word == "END":
                break
            output.append(word)
    return " ".join(output)
```

Now we put everything together in one function. It turns the sentence into numbers, and the encoder reads them. What comes back is h, the context vector. The first input for the decoder is START.

Then comes the loop. The decoder does one time step, and argmax gives us the position of the highest logit. That position is the number of the chosen word. We don't need softmax here, because the word with the highest logit also has the highest probability.

If the word is END, we stop. If it is any other word, we add it to our output, and at the end we join the words into a sentence. And the chosen word is already saved in token, so it becomes the next input.

But what if END never comes? Then the loop would run forever. So we allow at most eight words.

*On the screen: Cell 7 is typed. An arrow goes from token = logits.argmax() back to decoder(token, h), labelled "the chosen word goes back in".*

## 11. Translating ice melts

```python
print(translate("ice melts"))
```

Let's translate ice melts. We get fond glace la. These are the right three words, but they are in the wrong order. The answer should be la glace fond.

So is there a mistake in our code? Look at what it did. The encoder read both words, the decoder wrote one word at a time, and it stopped by itself when it chose END. All of that is what we wanted.

The problem is the weights. They are still random, so the network is only guessing. If you change the seed, you will get a different guess.

*On the screen: Cell 8 is typed and run. Output: fond glace la. Below it, what we wanted, what the code did correctly, and the results of two other seeds.*

## 12. What comes next

So our code works, but its weights have not learned anything yet. In the next video, we will see how training finds the right weights.

*On the screen: An arrow labelled "training" goes from random weights to trained weights.*
