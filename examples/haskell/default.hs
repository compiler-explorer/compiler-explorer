module Main where

sumOverArray :: [Int] -> Int
sumOverArray (x:xs) = x + sumOverArray xs
sumOverArray [] =  0

main :: IO ()
main = print (sumOverArray [1, 2, 3])
