# Vectors and matrices: video script

The narration of [the video](video.mp4), with a note on what each part shows on the whiteboard.

## 1. Vectors and matrices

Hello. This is a quick refresher on vectors and matrices. We will see why we need them, how to add and multiply them, and when we are allowed to.

*On the board: only the title, """Vectors and Matrices""".*

## 2. Why we study vectors and matrices

In these lectures, we are going to build neural networks ourselves. So let's look at what a network really does. You give it a word, a picture or a voice, and the first thing that happens is that it becomes numbers. From there, the network multiplies and adds those numbers, again and again, until it gets an answer.

Now think about how many numbers there are. If a thousand numbers go in and a thousand come out, one step can need a million multiplications. If we wrote them one by one, nobody could read it. And if a computer did them one by one, it would be very slow.

Vectors and matrices solve both problems. They let us write that whole step in one short line, and they let the computer do many of the multiplications at the same time. This is why neural networks are built with them. Once we know how to add and multiply them, we can follow the calculation inside a network and do it by hand.

*On the board, one slide: a word, a picture and a sound wave with arrows into a column of numbers, and """multiply, add, repeat""" beside a box labelled """neural network""". Below, on the left, a long list of single multiplications running off the board, labelled """1,000 × 1,000 = 1,000,000 multiplications""". On the right, the same step as one short line, a matrix times a vector.*

## 3. What they are

Take a student who got 5 in maths and 6 in physics. Neither number describes the student's result alone, so we keep them together. We also keep them in a fixed order, maths first and then physics. If we mix up the order, the maths mark becomes the physics mark. A list of numbers in a fixed order is called a vector.

But a class has many students. The next one got 7 in maths and 8 in physics, so that is another vector. If we put the two side by side, we get a table with rows and columns, and this table is called a matrix. So a vector holds the numbers of one student, and a matrix holds the numbers of the whole class.

*On the board, one slide: student 1 with """maths 5""" and """physics 6""", and the numbers moving into the column 5, 6, labelled """vector""". Then student 2 with the column 7, 8. The two columns move together to become a matrix with rows 5, 7 and 6, 8, labelled """matrix""", with rows marked """maths""" and """physics""" and columns marked """student 1""" and """student 2""".*

## 4. Rows, columns and size

Rows go across, and columns go down. To give the size of a matrix, we say the rows first and then the columns. Our matrix has two rows and two columns, so it is 2 by 2. If we also add the chemistry marks, it will have three rows, and the size will be 3 by 2.

A vector has a size too. The one for our first student has two rows and one column, so it is 2 by 1, and it is called a column vector. If we write the same numbers from left to right, it is a row vector, and the size is 1 by 2. The size matters, because it decides whether we can add or multiply.

*On the board: the matrix with rows 5, 7 and 6, 8, its rows and columns marked with arrows, and """2 × 2""" under it. Then the same matrix with a third row, 9, 4, marked """chemistry""", and """3 × 2""" under it. Below, 5, 6 as a column, labelled """column vector, 2 × 1""", and as a row, labelled """row vector, 1 × 2""".*

## 5. Adding

Let's start with adding. We add the numbers that are in the same position. So if we add the vectors 1, 4 and 2, 3, the top numbers give 3 and the bottom numbers give 7. Matrices work in the same way, position by position.

But what if one matrix is 2 by 3 and the other is 2 by 2? Then the numbers in the third column have nothing to be added to. So there is one condition for adding. Both must have the same number of rows and the same number of columns.

*On the board: the columns 1, 4 and 2, 3 with matching positions in the same colour, 1 + 2 = 3 and 4 + 3 = 7, and the answer 3, 7. Beside it, two 2 × 2 matrices added position by position, with rows 1, 2 and 3, 4 plus rows 5, 7 and 6, 8. All four sums are written out, 1 + 5 = 6, 2 + 7 = 9, 3 + 6 = 9 and 4 + 8 = 12, and the answer has rows 6, 9 and 9, 12. Then a 2 × 3 matrix next to a 2 × 2 matrix, with the third column circled in red and a cross. Under it, """same rows and same columns""".*

## 6. The dot product

Multiplying is different, because we don't go position by position. Let's start with the smallest case, a row vector multiplied by a column vector. Our row is 1, 2, and our column is 5, 6.

The first number in the row is multiplied by the first number in the column, and the second by the second. Then we add the results. 1 times 5 is 5, 2 times 6 is 12, and together they make 17. This is called the dot product. Two vectors go in, and a single number comes out. Every number needs a partner, so both vectors must have the same number of numbers.

*On the board: the row 1, 2 and the column 5, 6, with an arrow from 1 to 5 in blue and from 2 to 6 in red. 1 × 5 + 2 × 6 = 5 + 12 = 17 in the same colours, labelled """dot product""". Then a row of three beside a column of two, with the third number circled in red and """no partner""".*

## 7. Multiplying a matrix by a vector

Now let's write a second row, 3, 4, under our 1, 2. That gives us a matrix, and we multiply it by the same column. What do we do with two rows? We take one dot product for each row. The first row is the one we just did, and it gave 17. For the second row, we take 3 times 5 plus 4 times 6, which gives 39.

We write each result next to its row. So a matrix times a column vector gives us another column vector, and here it is 17, 39.

*On the board: the matrix with rows 1, 2 and 3, 4, labelled """A""", times the column 5, 6, with arrows only for the current row. Row 1: 1 × 5 + 2 × 6 = 5 + 12 = 17. Row 2: 3 × 5 + 4 × 6 = 15 + 24 = 39. The result is the column 17, 39.*

## 8. Multiplying two matrices

What if the second one is also a matrix? Let's take the matrix of our two students. Its first column is 5, 6, and its second column is 7, 8. So we multiply by one column at a time, just as we did now.

The first column gives 17, 39, which we already have. The second column works the same way and gives 23, 53. We put these two columns side by side, in the same order, and that is the answer.

*On the board: A, with rows 1, 2 and 3, 4, times B, the matrix of marks with rows 5, 7 and 6, 8. One column of B is lit at a time, with arrows for the current row only. First column: 17, 39. Second column: 1 × 7 + 2 × 8 = 7 + 16 = 23 and 3 × 7 + 4 × 8 = 21 + 32 = 53. The two columns join to make the answer, with rows 17, 23 and 39, 53.*

## 9. When can we multiply?

In each dot product, a row of the first matrix meets a column of the second one, and every number needs a partner. So the condition is that the first matrix must have as many columns as the second one has rows.

There is an easy way to check this. Write the two sizes next to each other, say 2 by 3 and 3 by 4. The two numbers in the middle are both 3, so we can multiply. The numbers at the two ends give the size of the answer, which is 2 by 4. Now take 2 by 3 and 2 by 3. We can add these two, because the sizes are the same. But we can't multiply them, because the middle numbers are 3 and 2.

*On the board: """columns of the first = rows of the second""". Then """2 × 3""" and """3 × 4""" side by side, with the middle 3 and 3 ringed in green, and the ends joined by a curve to """answer: 2 × 4""". Under it, """2 × 3""" and """2 × 3""", with """add""" and a green tick, and """multiply""" with the middle 3 and 2 ringed in red and a cross.*

## 10. Does the order matter?

With ordinary numbers, 2 times 3 and 3 times 2 are the same. Is that true for matrices? Let's swap the two matrices we multiplied. Now the first row is 5, 7, and it meets the column 1, 3. That gives 5 times 1 plus 7 times 3, which is 26. Before the swap, we had 17 in that place.

So when we multiply matrices, the order matters. And sometimes the swap is not even possible. If we swap the 2 by 3 and the 3 by 4, the middle numbers become 4 and 2, and they don't match.

*On the board: A × B with its answer on the left, and B × A on the right. All four sums for the swap: 5 × 1 + 7 × 3 = 26, 5 × 2 + 7 × 4 = 38, 6 × 1 + 8 × 3 = 30, 6 × 2 + 8 × 4 = 44, and the answer with rows 26, 38 and 30, 44. A """not equal""" sign between the two answers. Then """3 × 4""" and """2 × 3""", with the middle 4 and 2 ringed in red.*

## 11. What comes next

So now we can add and multiply vectors and matrices, and we know when it is allowed. In the next video, we will use them to build a network that remembers what it has read.

*On the board: """A + B""" and """A × B""" with their conditions, and an arrow to a box labelled """a network that remembers""".*
