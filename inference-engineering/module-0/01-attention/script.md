# Video script: How Attention Finds the Right Word

The narration of [the video](video.mp4) for [Lesson 0.1: Attention](README.md), with a note on what the board shows in each part.

## 1. How attention finds the right word

Hello. In this video, we will see how attention helps a model understand a word by looking back at the earlier words. We will follow two short messages that guests send to a hotel booking chatbot.

*On the board: only the title, “How Attention Finds the Right Word”.*

## 2. Which mouse?

Suppose a guest sends only one word to the chatbot, mouse. What should the chatbot do? It could be the small animal, or the one you use with a computer. From this word alone, nobody can say.

Now here is the full message. The kitchen for guests has a mouse. So it is the animal, and the hotel has to do something about it.

Let’s change just one word. The computer for guests has a mouse. Now it is the device, and there is nothing to worry about.

The word mouse is exactly the same in both messages. You knew what it meant only because you looked back at an earlier word, kitchen or computer. How can a model do the same?

*On the board: a phone with one message, “mouse”, and a question mark between a small animal and a computer mouse. Then the first message, with a curved arrow from “mouse” back to “kitchen” and the animal beside it. Under it, the second message, with an arrow from “mouse” back to “computer” and the device beside it. “mouse” is ringed in both and labelled “the same word”.*

## 3. The embedding of mouse

A model works with numbers, so every word first becomes a vector, which is called its embedding. The model learns these numbers in training. After that, mouse has the same embedding in every message, whether it is in a kitchen or next to a computer.

So the embedding alone can’t tell us which mouse it is. That information is in the earlier words, and the model needs a way to use them.

*On the board: the animal and the device, both labelled “mouse”. Arrows from both lead to one and the same column of numbers, labelled “embedding of mouse”.*

## 4. What earlier models lacked

The simplest way is to give the model the last few words, let’s say four. In our first message, they are for, guests, has and a. Kitchen is outside them, so the model never sees it.

An RNN doesn’t have this limit. It reads the words one by one, and its hidden state carries something from each of them, so kitchen can reach mouse. But the hidden state has a fixed size. It is like one small card for all your notes. Our seven words may fit on it. But a booking policy of 500 words has to fit on the same card, so many details get lost.

The RNN also has to decide too early. When it reads kitchen, it doesn’t know yet that a word like mouse will follow. So it must choose what to keep before it knows what it will need.

And it is slow. Each hidden state needs the one before it, so the words have to wait in a line. A GPU is fast because it does many calculations together, but here it can’t.

An LSTM is an improved RNN that can hold on to an important word for longer. But its memory also has a fixed size, and the words still wait in a line.

*On the board, two slides. First, “Fixed window of 4 words”, the seven words in boxes, with a frame around “for guests has a” and “kitchen” outside it. Then “RNN”, the seven words in boxes, entering one hidden state one after another. Beside it, a small note card that gets crowded, and the three problems written as the voice reaches them: “fixed size”, “decides too early”, “one word at a time”. At the end, “LSTM: remembers longer” with a tick, and “fixed size” and “one word at a time” still standing.*

## 5. Attention keeps every word

All of these models either cut off the past or squeeze it into one memory. So let’s not do that. We keep a vector for every word, and when we reach mouse, we let it look back at all of them. This is called attention.

In 2014, attention was added to an RNN that translated sentences. While writing each new word, it could look back at every word of the original sentence. Then in 2017, a paper called Attention Is All You Need removed the RNN. Now the words of the same text look at each other, and this is called self-attention. This model is the transformer, and most of today’s large language models are built on it.

*On the board: the seven words, each with its own small vector kept under it. Lines go from “mouse” back to all the words, and the line to “kitchen” is thick. Below, a timeline: 2014, “RNN + attention, Bahdanau, Cho and Bengio”, with a translated sentence looking at the original sentence. 2017, “the transformer, Vaswani et al.”, with the words of one sentence looking at each other, labelled “self-attention”.*

## 6. Our small example

In the real world, an embedding has hundreds or thousands of numbers, and every word of the message takes part. But to understand how attention works, we don’t need that many. So let’s take the first message, keep only the words kitchen, guests and mouse, and give each one an embedding of two numbers.

A real model finds all its numbers in training. They begin as random numbers, and they are changed a little, again and again, so that the model gets better at predicting the next word. I have chosen ours by hand, so that the sums stay easy. Kitchen is 2, 0. Guests is 0, 2. And mouse is 0, 1.

*On the board: “real world: 512 numbers for each word in the 2017 transformer” beside “ours: 2 numbers”. Then three columns, labelled “embedding of kitchen” \[2, 0\], “embedding of guests” \[0, 2\] and “embedding of mouse” \[0, 1\]. A small note says “real model: found by training. Ours: chosen by hand”.*

## 7. Attention weights

We want to give mouse a new vector that also carries something from kitchen. To make it, we have to mix the vectors of the earlier words into one. Let’s try it with just kitchen and guests.

The simplest way is a plain average, where each word counts for half. We get 1, 1, which is exactly halfway between kitchen and guests. But guests tells us nothing about the mouse, and still it takes up half of the result.

Kitchen is the word that helps, so it should count more. Let’s say kitchen counts for 0.8, and guests for only 0.2. Now we get 1.6, 0.4, and that is close to kitchen. This is a weighted average. Your final marks work in the same way, when the exam counts for 80% and the project for 20%. In attention, these shares are called attention weights.

But we could choose 0.8 and 0.2 only because we already know which word helps. The model doesn’t know it, and in another message it will be another word. So the model has to calculate the weights itself. How can it do that?

*On the board: a small graph with “kitchen” at (2, 0) and “guests” at (0, 2), joined by a line. First 0.5 × \[2, 0\] + 0.5 × \[0, 2\] = \[0.5 × 2 + 0.5 × 0, 0.5 × 0 + 0.5 × 2\] = \[1, 1\], and the point appears in the middle of the line. Then 0.8 × \[2, 0\] + 0.2 × \[0, 2\] = \[0.8 × 2 + 0.2 × 0, 0.8 × 0 + 0.2 × 2\] = \[1.6, 0.4\], and the point slides close to “kitchen”. All vectors are drawn as columns. 0.8 and 0.2 are ringed and labelled “attention weights”. Beside them, a small mark sheet with exam 80% and project 20%. At the end, “0.8 and 0.2, from where?”.*

## 8. Comparing the embeddings

To get the weights, we first need one number for each word that says how well it matches mouse. This number is called a score.

A simple way to compare two vectors is the dot product. We multiply the numbers in the same positions and add the results. If both vectors have large numbers in the same positions, the dot product is large.

Let’s compare the embedding of mouse with the other two. Kitchen gets 0, and guests gets 2. So guests wins, and that is the wrong word.

Why did this fail? An embedding says what a word is. A guest and a mouse are both living beings, so their embeddings are alike. But mouse isn’t looking for a word that is like itself. It is looking for a word that tells us which mouse it is, such as kitchen, cheese or computer. What a word is and what it looks for are two different things, and one vector can’t say both.

*On the board: the embedding of mouse beside the embedding of kitchen, with matching colours joining the same positions, 0 × 2 + 1 × 0 = 0. Then with the embedding of guests, 0 × 0 + 1 × 2 = 2. The results are labelled “score”, and 2 gets a red cross. Then the word “mouse” with two empty labels, “what I am” and “what I look for”, and only one vector to fill them.*

## 9. Query and key

Think of how you search on a booking site. You type beach, under 3,000 rupees. Every hotel has its own tags, such as beach or free breakfast. The site compares your search with the tags of every hotel. The search and the tags do different jobs, so they are written separately.

Attention does the same. Every word gets a query, which says what it is looking for. And every word gets a key, which says what it can be found by.

Both of them are made from the embedding. We multiply it by the query weight matrix to get the query, and by the key weight matrix to get the key. Each matrix takes in two numbers and gives out two, so it has two rows and two columns. Each row decides how much the two embedding numbers count in one number of the result. In a real model, training finds these values too. Ours are again chosen by hand.

The same two matrices are used for every word. So the model doesn’t store a special rule for mouse. It learns one way to turn any word into a query, and one way to turn any word into a key.

*On the board, two slides. First, a booking site with the search “beach, under ₹3,000” and three hotel cards with their tags, and lines from the search to each card. “Query” is written at the search and “key” at the tags. Then the embedding in the middle, with one arrow through the query weight matrix, W\_Q, rows 0, 1 and 1, 1, to “query”, and another through the key weight matrix, W\_K, rows 2, 0 and 1, 2, to “key”. One row of W\_Q is marked “how much each embedding number counts”.*

## 10. The scores

Let’s start with the query of mouse. We multiply the query weight matrix by the embedding of mouse, and we get 1, 1. In the same way, the key weight matrix gives us the keys. The key of kitchen is 4, 2, and the key of guests is 0, 4. Mouse has a key too, which is 0, 2, because a word can also look at itself.

Don’t look for a meaning in each of these numbers. Training only makes sure that a query and a key match well when their words belong together.

Now we compare again, but this time the query of mouse meets each key. Kitchen gets a score of 6, guests gets 4, and mouse gets 2. So kitchen wins. The embeddings are the same as before, but now mouse has a way to say what it is looking for.

*On the board, two slides. First, W\_Q × embedding of mouse with arrows for the current row, 0 × 0 + 1 × 1 = 1 and 1 × 0 + 1 × 1 = 1, labelled “query of mouse”. Then W\_K × each embedding. Kitchen: 2 × 2 + 0 × 0 = 4 and 1 × 2 + 2 × 0 = 2. Guests: 2 × 0 + 0 × 2 = 0 and 1 × 0 + 2 × 2 = 4. Mouse: 2 × 0 + 0 × 1 = 0 and 1 × 0 + 2 × 1 = 2. They are labelled “key of kitchen”, “key of guests” and “key of mouse”. Second slide: the query of mouse against each key, kitchen 1 × 4 + 1 × 2 = 6, guests 1 × 0 + 1 × 4 = 4, mouse 1 × 0 + 1 × 2 = 2. The column is labelled “scores”, and 6 is ringed in green.*

## 11. Scaling the scores

Next, softmax will turn these scores into weights. But first we have to take care of one danger. A dot product adds one product for every position. Ours adds only two, but in the 2017 transformer, the query weight matrix gave out queries of 64 numbers. So the scores could become very large.

With very large scores, softmax gives almost all the weight to one word. After that, a small change in the matrices hardly changes the result. But training works through small changes, so the model would hardly learn.

So we first make the scores smaller. In a real model, some of the products are positive and some are negative, so they partly cancel each other. The maths shows that the typical size of a score then grows only with the square root of the number of positions. And that is what we divide by. Our keys have two positions, so we divide by the square root of 2. The scores become 4.24, 2.83 and 1.41.

*On the board: “ours: 2 products” beside “2017 transformer: 64 products”. Then two small bar charts of weights, “large scores” with almost everything on one word, and “scaled scores” with the weight shared. Then 6 ÷ 1.414 = 4.243, 4 ÷ 1.414 = 2.828 and 2 ÷ 1.414 = 1.414, labelled “scaled scores”, with “√2 = 1.414, 2 = positions in the key”.*

## 12. Softmax

We need weights between 0 and 1 that add up to 1, and softmax can make them from any list of scores. It raises e to the power of each score, which makes every number positive. Then it divides each one by the total.

Now kitchen gets about 77% of the attention, and guests gets about 19%. Mouse keeps less than 5% for itself. Remember the 0.8 and 0.2 that we chose because we knew which word helps? This time the weights came out of the query and the keys, and kitchen wins again.

*On the board: e^4.243 = 69.6, e^2.828 = 16.9 and e^1.414 = 4.1, total = 90.6. Then 69.6 ÷ 90.6 = 0.768, 16.9 ÷ 90.6 = 0.187 and 4.1 ÷ 90.6 = 0.045, labelled “attention weights”, with a bar for each word. In the corner, the earlier 0.8 and 0.2.*

## 13. The value

So mouse knows where to look. But what should it take from there? Let’s go back to the booking site. The tags helped you find the hotel. But once you click on it, you don’t want the tags. You want the page with its rooms, prices and photos.

In the same way, a key only helps a word to be found. So every word gets a third vector, called the value, which holds the information it hands over. It comes from a third matrix, the value weight matrix. The value of kitchen is 2, 6, the value of guests is 4, 2, and the value of mouse is 2, 1.

Now we take the weighted average, but of the values this time. We multiply each value by its attention weight and add the three results. We get 2.37, 5.03, which is close to the value of kitchen. The embedding of mouse knew nothing about any kitchen, and now its new vector is made mostly from kitchen. In a full transformer, this is then added to the embedding of mouse, so that mouse keeps its own meaning as well.

*On the board, two slides. First, the hotel card from the booking site opens into its page, labelled “value”. Then W\_V, rows 1, 2 and 3, 1, times each embedding. Kitchen: 1 × 2 + 2 × 0 = 2 and 3 × 2 + 1 × 0 = 6. Guests: 1 × 0 + 2 × 2 = 4 and 3 × 0 + 1 × 2 = 2. Mouse: 1 × 0 + 2 × 1 = 2 and 3 × 0 + 1 × 1 = 1. Second slide: 0.768 × \[2, 6\] + 0.187 × \[4, 2\] + 0.045 × \[2, 1\], drawn as columns, with the sums 1.536 + 0.748 + 0.090 = 2.37 and 4.608 + 0.374 + 0.045 = 5.03. The result is labelled “new vector of mouse”, next to “value of kitchen” \[2, 6\].*

## 14. Kitchen or computer?

Now let’s go to the second message, the computer for guests has a mouse. The three matrices stay the same. The embedding of mouse is the same too, so its query is still 1, 1. The only new word is computer, in the place of kitchen. Let’s give it the embedding 0, 3.

The rest works just as we saw with kitchen. Computer also gets a score of 6, so it also gets about 77% of the attention. But it hands over something else. Its value is 6, 3, and the value of kitchen was 2, 6. So this time, the new vector of mouse is 5.45, 2.72.

Remember that mouse started with the same embedding in both messages. After looking back, it has two different vectors, one made mostly from kitchen and one made mostly from computer. That is how the model can tell the animal from the device.

*On the board: both messages from part 2 return. Below, the calculation for computer. Key: 2 × 0 + 0 × 3 = 0 and 1 × 0 + 2 × 3 = 6. Score: 1 × 0 + 1 × 6 = 6. The scores are 6, 4 and 2 again, so the attention weights are again 0.768, 0.187 and 0.045. Value: 1 × 0 + 2 × 3 = 6 and 3 × 0 + 1 × 3 = 3. Then 0.768 × \[6, 3\] + 0.187 × \[4, 2\] + 0.045 × \[2, 1\], drawn as columns, with the sums 4.608 + 0.748 + 0.090 = 5.45 and 2.304 + 0.374 + 0.045 = 2.72. Then a graph with one starting point, “embedding of mouse” (0, 1), and two arrows, one to (2.37, 5.03) with the animal and one to (5.45, 2.72) with the device.*

## 15. Every word looks back

We followed only the last word, but every word has its own query and does the same. There is just one rule. When a language model is writing, the next word doesn’t exist yet. In training, the whole text is there, but the model is learning to predict the next word, so it must not see it. So each word may look only at itself and the words before it. The scores of later words are set to minus infinity, and softmax turns them into 0. This is called the causal mask.

Here are the attention weights of our three words, one row for each. No row needs the result of another row. So when the whole message is already there, a GPU can calculate all the rows together. The words no longer wait in a line, as they did in the RNN.

*On the board: a table with the rows kitchen, guests and mouse, and the same three words as columns. Row kitchen: 1, 0, 0. Row guests: 0.944, 0.056, 0. Row mouse: 0.768, 0.187, 0.045. The three cells of later words are first −∞ and then turn into 0, and they are shaded and labelled “causal mask”. Then a GPU sends out all three rows at once, and beside it is a small RNN with its words in a line.*

## 16. The attention formula

All of these steps fit in one line, and this is the formula from the 2017 paper. Q, K and V hold the queries, keys and values of all the words. Q times K transposed compares every query with every key, so it gives all the scores. Then we divide by the square root of d k, which is the number of positions in a key. The causal mask isn’t written here, but it comes in at this point. Softmax then turns the scores into attention weights, and multiplying by V gives the weighted average of the values.

*On the board: Attention(Q, K, V) = softmax(Q Kᵀ ÷ √dₖ) V. Each part lights up as the voice reaches it, and its real values from our example appear under it. Q has the rows 0, 2 and 2, 2 and 1, 1. K has the rows 4, 2 and 0, 4 and 0, 2. V has the rows 2, 6 and 4, 2 and 2, 1. √dₖ is 1.414. The rows are labelled kitchen, guests and mouse, with a note, “each word is a row here, and the causal mask is applied before softmax”.*

## 17. What comes next

But there is a problem left. If we swap kitchen and guests, mouse still gets exactly the same new vector, so attention doesn’t know the order of the earlier words. We will learn how to fix that in the next video, when we build a full transformer.

*On the board: “kitchen, guests, mouse” and “guests, kitchen, mouse”, with the same new vector of mouse, \[2.37, 5.03\], under both. Below, “the cat chased the mouse” and “the mouse chased the cat”, with “not the same meaning” between them. Then “Next video: the transformer”.*
