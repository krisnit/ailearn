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

To answer that, let’s see what a model has when it reads mouse. A model works with numbers, so every word first becomes a vector, which is called its embedding. The model learns these numbers in training. After that, mouse has the same embedding in every message, whether it is in a kitchen or next to a computer.

So the embedding alone can’t tell us which mouse it is. What could tell us is in the earlier words. So mouse needs a new vector, one that also carries something from the earlier words. Making this new vector is our goal in this video.

*On the board: the animal and the device, both labelled “mouse”. Arrows from both lead to one and the same column of numbers, labelled “embedding of mouse”. Then an arrow from it to an empty column, “new vector of mouse”, with “+ something from the earlier words” on the arrow, labelled “our goal”.*

## 4. Before attention

So how can a model bring in the earlier words? Attention is today’s answer, but it wasn’t the first one. Before it came the fixed window, the RNN and the LSTM. Let’s go through them in this order, because each one improves on the one before.

The simplest idea is to hand all the earlier words to a neural network. But an ordinary feedforward network has an input of a fixed size, and a message can have any length. So we have to decide in advance how many words it takes. Let’s say four, only to keep our example small. Along with each word, the model gets the four words before it, and this group is called the window.

When it reaches mouse, the window holds for, guests, has and a. Kitchen is just one word further back, but there is no place left for it. So the model never sees kitchen, and it can’t know that this mouse is the animal.

A bigger window only moves the problem. Whatever size we choose, a longer message will have words outside it. So we need a network that can read a message of any length.

An RNN can do that. It reads the words one by one, and its hidden state carries something from each of them, so kitchen can now reach mouse. This solves the problem of the window, but it brings three new problems.

The first is forgetting. The hidden state has the same size however long the message is. It is like one small card for all your notes. Our seven words may fit on it. But a booking policy of 500 words has to fit on the same card, so many details get lost.

The second is that it has to choose too early. When the RNN reads kitchen, it doesn’t know yet that a word like mouse will follow. So it must decide what to keep on the card before it knows what it will need.

The third is speed. Each hidden state needs the one before it, so the words have to wait in a line. A GPU is fast because it does many calculations together, but here it can’t.

The LSTM helps with the first problem. It learns what to keep and what to forget, so an important word like kitchen can stay on the card for longer. But the card is still the same size, the choice is still made early, and the words still wait in a line.

*On the board, three slides. First, “Before attention”, four boxes joined by arrows, “fixed window”, “RNN”, “LSTM” and “attention”, with “each one improves on the one before”. Then “A fixed window of 4 words”, the seven words in boxes, and under them a feedforward network with one place for “mouse” and four empty places for the earlier words. A frame, labelled “window”, goes around “for guests has a”. These four words go down into the four places, and the arrow from “kitchen” is crossed out, with “no place left”. Below, “needed: a network that can read any length”. Then “RNN and LSTM”, the seven words entering one hidden state one after another, and a small note card that gets crowded. Beside it, a table with the three problems as rows, “forgets details”, “chooses too early”, “one word at a time”, and the columns RNN and LSTM. RNN gets three red crosses. LSTM gets “better” for the first and red crosses for the other two.*

## 5. Attention keeps every word

These problems have one cause. Everything about the earlier words has to pass through a single memory, one word after another. So let’s not use a single memory at all. We keep a vector for every word. Then, when we reach mouse, it can look back at all of them and take what it needs. This is called attention.

The idea came in two steps. In 2014, attention was added to an RNN that translated sentences. While writing each new word, it could look back at every word of the original sentence. But the RNN was still there, so the words still waited in a line. Then in 2017, a paper called Attention Is All You Need removed the RNN. Now the words of the same text look at each other directly, and this is called self-attention. The model in that paper is the transformer, and most of today’s large language models are built on it.

So that is the idea. But what does it mean for one vector to look at another? And what exactly does it take? Let’s work that out with a small example.

*On the board, two slides. First, the one small card crossed out, and the seven words, each with its own small vector kept under it. Lines go from “mouse” back to all the words, and the line to “kitchen” is thick. Then a timeline: 2014, “RNN + attention, Bahdanau, Cho and Bengio”, with a translated sentence looking at the original sentence and “still one word at a time”. 2017, “the transformer, Vaswani et al.”, with the words of one sentence looking at each other, labelled “self-attention”. At the end, two questions, “how does a word look?” and “what does it take?”.*

## 6. Our small example

In the real world, an embedding has hundreds or thousands of numbers, and every word of the message takes part. That is too much to work out by hand, so let’s make it smaller. We will keep only three words of the first message. Mouse is the word we want to understand, and kitchen is the word that should help it. Guests doesn’t help, and we keep it to see if attention can tell the difference.

Each of these words needs an embedding. A real model finds the numbers in training, by changing random numbers a little, again and again. We haven’t trained a model, so for our example, let’s simply pick two small numbers for each word. Kitchen is 2, 0. Guests is 0, 2. And mouse is 0, 1.

The exact numbers are not important. But look at mouse. It is close to guests, because one meaning of mouse is a living being, like a guest. And it is far from kitchen, which is a place. Words with similar meanings usually get similar embeddings in a real model too.

*On the board: “real model: hundreds or thousands of numbers for each word” beside “ours: 2 numbers”. The seven words of the first message, with three of them ringed and labelled, “mouse: the word to understand”, “kitchen: should help”, “guests: does not help”. Then three columns, labelled “embedding of kitchen” \[2, 0\], “embedding of guests” \[0, 2\] and “embedding of mouse” \[0, 1\], with a note, “picked by us, a real model finds them in training”. At the end, a small graph with the three words as points, where “mouse” is close to “guests” and far from “kitchen”.*

## 7. Attention weights

Now let’s make the new vector of mouse. It needs something from the earlier words, but how much from each one? To keep it short, let’s use only kitchen and guests for now.

The simplest answer is a plain average, where each word counts for half. We get 1, 1, which is exactly halfway between kitchen and guests. But guests tells us nothing about the mouse, and still it takes up half of the result. In a longer message it gets worse, because kitchen is then only one word among hundreds.

So kitchen should count more than the others. Let’s say kitchen counts for 0.8, and guests for only 0.2. Now we get 1.6, 0.4, and that is close to kitchen. This is a weighted average. Your final marks work in the same way, when the exam counts for 80% and the project for 20%. In attention, these shares are called attention weights.

But we could choose 0.8 and 0.2 only because we already know which word helps. The model doesn’t know it, and in another message it will be another word. So the model has to calculate the attention weights itself, and that is our next question.

*On the board: a small graph with “kitchen” at (2, 0) and “guests” at (0, 2), joined by a line. First 0.5 × \[2, 0\] + 0.5 × \[0, 2\] = \[0.5 × 2 + 0.5 × 0, 0.5 × 0 + 0.5 × 2\] = \[1, 1\], and the point appears in the middle of the line. Then 0.8 × \[2, 0\] + 0.2 × \[0, 2\] = \[0.8 × 2 + 0.2 × 0, 0.8 × 0 + 0.2 × 2\] = \[1.6, 0.4\], and the point slides close to “kitchen”. All vectors are drawn as columns. 0.8 and 0.2 are ringed and labelled “attention weights”. Beside them, a small mark sheet with exam 80% and project 20%. At the end, “0.8 and 0.2, how can the model find them?”.*

## 8. Comparing the embeddings

A word that is more useful to mouse should get a bigger weight. So for each word, we first need one number that says how useful it is to mouse. This number is called a score.

But how can the model measure that? So far, all it has for each word is the embedding. So the first thing to try is to compare embeddings. If the embedding of an earlier word is like the embedding of mouse, that word gets a high score.

We can compare two vectors with a dot product. We multiply the numbers in the same positions and add the results. If both vectors have large numbers in the same positions, the dot product is large.

Kitchen gets 0, and guests gets 2. So guests wins, and that is the wrong word.

Why did this fail? We compared what the words are. A mouse can be a living being, like a guest, so their embeddings are alike. But mouse doesn’t need a word just because it is alike. It needs a word that tells us which mouse it is. Kitchen does that, though a kitchen is nothing like a mouse.

So what a word is looking for is different from what the word itself is. One embedding can’t say both. That is why we need two vectors for each word, one for what it is looking for, and one that lets other words find it.

*On the board, two slides. First, “score: how useful is this word to mouse?”. Then the embedding of mouse beside the embedding of kitchen, with matching colours joining the same positions, 0 × 2 + 1 × 0 = 0. Then with the embedding of guests, 0 × 0 + 1 × 2 = 2. The results are labelled “score”, and 2 gets a red cross. Second slide: a guest and a mouse, labelled “alike”. Below, “mouse” with its one embedding crossed out and two empty vectors instead, “what it is looking for” and “how it can be found”.*

## 9. Query and key

We use the same idea every time we search on a booking site. You type what you want, such as a beach and free breakfast. Your search isn’t a hotel, and it doesn’t look like one. But every hotel has tags, such as beach, pool or free breakfast. The site compares your search with these tags, and that is how it finds the right hotel.

In attention, every word has both. The vector that says what a word is looking for is its query, like your search. The vector that lets other words find it is its key, like the tags of a hotel. So now we won’t compare two embeddings. We will compare the query of mouse with the key of each word.

But where do the query and the key come from? The embedding already holds what the model knows about a word. So we don’t need new information, we only need to bring out two different sides of it. A matrix can do that, because multiplying by a matrix turns one vector into another.

So we use two matrices. The query weight matrix turns the embedding into a query, and the key weight matrix turns it into a key. Each one takes in two numbers and gives out two, so it has two rows and two columns. Each row decides how much the two embedding numbers count in one number of the result. In a real model, training finds these values too. Ours are again chosen by hand.

The same two matrices are used for every word. So the model doesn’t need a special rule for mouse.

*On the board, two slides. First, a booking site with the search “beach, free breakfast” and three hotel cards with their tags, and lines from the search to each card. “Query” is written at the search and “key” at the tags. Below, the two empty vectors of “mouse” from the last slide get their names, “query” and “key”. Then the embedding in the middle, with one arrow through the query weight matrix, W\_Q, rows 0, 1 and 1, 1, to “query”, and another through the key weight matrix, W\_K, rows 2, 0 and 1, 2, to “key”. One row of W\_Q is marked “how much each embedding number counts”.*

## 10. The scores

Now we can repeat the comparison that failed. First we need the query of mouse. We multiply the query weight matrix by the embedding of mouse, and we get 1, 1. In the same way, the key weight matrix gives us the keys. The key of kitchen is 4, 2, and the key of guests is 0, 4. Mouse also looks at itself, because its own meaning should count too. So it has a key as well, which is 0, 2.

Don’t look for a meaning in each of these numbers. In training, the matrices change until a query matches the keys of the words that help it.

Now the query of mouse meets each key, again with a dot product. Kitchen gets a score of 6, guests gets 4, and mouse gets 2. So this time kitchen wins. The embeddings are the same as before, but now mouse has a way to say what it is looking for.

*On the board, two slides. First, W\_Q × embedding of mouse with arrows for the current row, 0 × 0 + 1 × 1 = 1 and 1 × 0 + 1 × 1 = 1, labelled “query of mouse”. Then W\_K × each embedding. Kitchen: 2 × 2 + 0 × 0 = 4 and 1 × 2 + 2 × 0 = 2. Guests: 2 × 0 + 0 × 2 = 0 and 1 × 0 + 2 × 2 = 4. Mouse: 2 × 0 + 0 × 1 = 0 and 1 × 0 + 2 × 1 = 2. They are labelled “key of kitchen”, “key of guests” and “key of mouse”. Second slide: the query of mouse against each key, kitchen 1 × 4 + 1 × 2 = 6, guests 1 × 0 + 1 × 4 = 4, mouse 1 × 0 + 1 × 2 = 2. The column is labelled “scores”, and 6 is ringed in green.*

## 11. Softmax

We have the scores, but we can’t use them as weights yet. Remember the 0.8 and 0.2. They were shares, so together they made 1. Our scores are 6, 4 and 2, and in a real model, a score can even be negative. So we need a way to turn any list of scores into shares.

Softmax does this in two steps. It raises e to the power of each score, which makes every number positive, and the highest score stays the highest. Then it divides each one by the total, so that the results add up to 1. Kitchen gets about 87% of the attention, guests gets about 12%, and the little that is left goes to mouse itself.

*On the board: “6, 4, 2” beside “0.8, 0.2, shares that add up to 1”. Then e^6 = 403.4, e^4 = 54.6 and e^2 = 7.4, total = 465.4. Then 403.4 ÷ 465.4 = 0.867, 54.6 ÷ 465.4 = 0.117 and 7.4 ÷ 465.4 = 0.016, with a bar for each word.*

## 12. Scaling the scores

This works for our small scores, but look at how strongly softmax reacts. Kitchen is only 2 points ahead of guests, and already its share is about seven times as big. If it were 20 points ahead, kitchen would get almost everything.

In a real model, such large scores do happen. A dot product adds one product for every position. Ours adds only two, but in the 2017 transformer, a query had 64 numbers. The more products we add, the larger the scores can become.

When one word gets almost everything, the other words can’t add anything. Training becomes hard as well. It works through small changes, and now a small change in the matrices hardly changes the weights. So we have to make the scores smaller before softmax.

But how much smaller? In a real model, some of the products are positive and some are negative, so they partly cancel each other. The maths shows that the typical size of a score then grows with the square root of the number of positions. With 64 positions, it is about 8 times as large, not 64 times. So we divide by this square root. Our keys have two positions, so we divide by the square root of 2, and the scores become 4.24, 2.83 and 1.41.

Now softmax gives kitchen about 77%, guests about 19%, and mouse less than 5%. Kitchen still wins, but guests and mouse keep a little more. These are the attention weights we were looking for. This time they came out of the queries and keys. We picked our matrices by hand, but a real model finds them in training. So nobody has to tell it which word helps.

*On the board, two slides. First, the scores of kitchen and guests, “2 points ahead: 7.4 times the share” and “20 points ahead: almost everything”, with two small bar charts. Under them, “ours: 2 products” beside “2017 transformer: 64 products”. Second slide: 6 ÷ 1.414 = 4.243, 4 ÷ 1.414 = 2.828 and 2 ÷ 1.414 = 1.414, labelled “scaled scores”, with “√2 = 1.414, 2 = positions in the key”. Then e^4.243 = 69.6, e^2.828 = 16.9 and e^1.414 = 4.1, total = 90.6, and 69.6 ÷ 90.6 = 0.768, 16.9 ÷ 90.6 = 0.187 and 4.1 ÷ 90.6 = 0.045, labelled “attention weights”, with a bar for each word. In the corner, the earlier 0.8 and 0.2.*

## 13. The value

Now we have the weights, so we can go back to the weighted average and make the new vector of mouse. But an average of what? With 0.8 and 0.2, we mixed the embeddings, because we had nothing else. But an embedding holds everything about a word, and mouse needs only the part that helps it.

Think of the booking site once more. The tags helped you find the hotel. But once you click on it, you don’t want the tags. You want the page with its rooms, prices and photos. In the same way, the key only helps a word to be found. So every word gets a third vector, which holds the information it hands over, and this is called its value.

The value is made in the same way as the query and the key, with a matrix of its own, the value weight matrix. We pick its numbers by hand again. The value of kitchen is 2, 6, the value of guests is 4, 2, and the value of mouse is 2, 1.

Now we take the weighted average of these values. We multiply each value by its attention weight and add the three results. We get 2.37, 5.03, and this is the new vector of mouse. It is close to the value of kitchen. The embedding of mouse knew nothing about any kitchen, but the new vector is made mostly from kitchen. In a full transformer, it is then added to the embedding, so that mouse keeps its own meaning as well.

*On the board, three slides. First, “0.768, 0.187, 0.045 of what?”. The hotel card from the booking site opens into its page, labelled “value”. Second slide: W\_V, rows 1, 2 and 3, 1, times each embedding. Kitchen: 1 × 2 + 2 × 0 = 2 and 3 × 2 + 1 × 0 = 6. Guests: 1 × 0 + 2 × 2 = 4 and 3 × 0 + 1 × 2 = 2. Mouse: 1 × 0 + 2 × 1 = 2 and 3 × 0 + 1 × 1 = 1. Third slide: 0.768 × \[2, 6\] + 0.187 × \[4, 2\] + 0.045 × \[2, 1\], drawn as columns, with the sums 1.536 + 0.748 + 0.090 = 2.37 and 4.608 + 0.374 + 0.045 = 5.03. The result is labelled “new vector of mouse”, next to “value of kitchen” \[2, 6\].*

## 14. Kitchen or computer?

Does this new vector really tell the two mice apart? Let’s check with the second message, the computer for guests has a mouse. The three matrices stay the same. The embedding of mouse is the same too, so its query is still 1, 1. The only new word is computer, in the place of kitchen. Let’s give it the embedding 0, 3. It is also close to mouse, because the other meaning of mouse is a device.

The rest works just as we saw with kitchen. Computer also gets a score of 6, so it also gets about 77% of the attention. But it hands over something else. Its value is 6, 3, and the value of kitchen was 2, 6. So this time, the new vector of mouse is 5.45, 2.72.

So mouse started with the same embedding in both messages, and after looking back, it has two different vectors. One is made mostly from kitchen, and the other mostly from computer. So the rest of the model can now treat them as two different things, an animal and a device.

*On the board: both messages from part 2 return. Below, the calculation for computer. Key: 2 × 0 + 0 × 3 = 0 and 1 × 0 + 2 × 3 = 6. Score: 1 × 0 + 1 × 6 = 6. The scores are 6, 4 and 2 again, so the attention weights are again 0.768, 0.187 and 0.045. Value: 1 × 0 + 2 × 3 = 6 and 3 × 0 + 1 × 3 = 3. Then 0.768 × \[6, 3\] + 0.187 × \[4, 2\] + 0.045 × \[2, 1\], drawn as columns, with the sums 4.608 + 0.748 + 0.090 = 5.45 and 2.304 + 0.374 + 0.045 = 2.72. Then a graph with one starting point, “embedding of mouse” (0, 1), and two arrows, one to (2.37, 5.03) with the animal and one to (5.45, 2.72) with the device.*

## 15. Every word looks back

So far, only mouse has looked back. But every word needs a new vector, so every word does the same with its own query. There is just one rule. When a language model is writing, the next word doesn’t exist yet. In training, the whole text is there, but the model is learning to predict the next word, so it must not see it. So each word may look only at itself and the words before it. The scores of later words are set to minus infinity, and e to the power of minus infinity is 0. So softmax gives later words no attention at all. This is called the causal mask.

Let’s put the attention weights of our three words in a table, one row for each. Kitchen has nothing before it, so it gives all its attention to itself. Guests can look at kitchen and at itself, and mouse can look at all three.

Now every word can look back. So are the three problems of the RNN gone? Kitchen can’t be lost from a crowded card, because every word keeps its own key and value. Nothing has to be chosen too early, because mouse looks for what it needs only when we reach it. And no row needs the result of another row. So when the whole message is already there, a GPU can calculate all the rows together, and the words no longer wait in a line.

*On the board: a table with the rows kitchen, guests and mouse, and the same three words as columns. Row kitchen: 1, 0, 0. Row guests: 0.944, 0.056, 0, with its scores 12 and 8 small beside it. Row mouse: 0.768, 0.187, 0.045. The three cells of later words are first −∞ and then turn into 0, and they are shaded and labelled “causal mask”. Then the table of problems from part 4 returns with a new column, “attention”, and the three rows get a green tick one by one. At the last one, a GPU sends out all three rows at once.*

## 16. The attention formula

We have gone through every step, and the 2017 paper writes them all in one line. Q, K and V hold the queries, keys and values of all the words, with one word in each row. First, we need the scores. Q times K transposed compares every query with every key. Transposed only means that K is turned on its side, so that each query can meet each key. Then we divide by the square root of d k, which is the number of positions in a key. The causal mask isn’t written here, but it comes in at this point. Softmax then turns the scores into attention weights. Multiplying by V gives the weighted average of the values, and that is the new vector of every word.

*On the board: Attention(Q, K, V) = softmax(Q Kᵀ ÷ √dₖ) V. Each part lights up as the voice reaches it, and its real values from our example appear under it. Q has the rows 0, 2 and 2, 2 and 1, 1. K has the rows 4, 2 and 0, 4 and 0, 2. V has the rows 2, 6 and 4, 2 and 2, 1. √dₖ is 1.414. The rows are labelled kitchen, guests and mouse, with a note, “each word is a row here, and the causal mask is applied before softmax”.*

## 17. What comes next

But there is a problem left. If we swap kitchen and guests, mouse still gets exactly the same new vector, even when the order changes the meaning. We will learn how attention can use the order of the words in the next video, when we build a full transformer.

*On the board: “kitchen, guests, mouse” and “guests, kitchen, mouse”, with the same new vector of mouse, \[2.37, 5.03\], under both. Below, “the cat chased the mouse” and “the mouse chased the cat”, with “not the same meaning” between them. Then “Next video: the transformer”.*
