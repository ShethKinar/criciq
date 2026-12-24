# How CricIQ works

## Win probability model
A logistic regression with spline features predicts, before every ball, the chance that the batting side wins. In a chase its main input is a dynamic-programming table: the exact odds of average players scoring the runs needed with the balls and wickets left, at the scoring level of that ground. It knows nothing about injuries, dew or who is batting.

## Par score
Par is the expected first-innings total at a ground: the average of the last 60 IPL first innings plus the ground's own difference, shrunk towards zero when few matches were played there. It uses only earlier matches.

## Player ratings and shrinkage
A rating says how often a player produces each result (dot, single, four, six, wicket) compared with what an average player would have done in the same overs, seasons and chase pressure. Small samples are pulled towards average, so three lucky sixes do not make a star.

## Head-to-head records
Batter against bowler records are usually a handful of balls. Tested on seasons the model had not seen, adding them did not improve predictions, so CricIQ ignores them and combines the two players' overall ratings.

## Simulator and captain's call
To compare bowlers, the rest of the innings is played thousands of times with each choice. Every option meets the same random numbers, so differences come from the decision. When the gap is smaller than the simulation noise the app says it is too close to call.

## Elo team strength
Each franchise has an Elo rating, updated after every match and pulled back towards 1500 between seasons because squads change.

## Known limits
The data covers IPL matches only. There is no ball tracking, pitch report, weather, field setting or injury news. The simulator does not know that a batter is well set or tired.
