# LLM-Gomoku: A Large Language Model-Based System for Strategic Gomoku with Self-Play and Reinforcement Learning

Source: https://arxiv.org/abs/2503.21683v1

Local PDF: [10_LLM_Gomoku_Self_Play_RL.pdf](10_LLM_Gomoku_Self_Play_RL.pdf)

This is automatically extracted PDF text, not an author-provided Markdown version. Reading order, equations, tables, ligatures, and figures may be imperfect. Use the original PDF for authoritative content and pagination.

## PDF Page 1

1 
 
 
Abstract 
In recent years, large language models (LLMs) 
have shown significant advancements in natu-
ral language processing (NLP), with strong ca-
pabilities in generation, comprehension, and 
reasoning. These models have found applica-
tions in education, intelligent decision-making, 
and gaming. However, effectively utilizing 
LLMs for strategic planning and decision-mak-
ing in the game of Gomoku remains a challenge. 
This study aims to develop a Gomoku AI sys-
tem based on LLMs, simulating the human 
learning process of playing chess. The system 
is designed to understand and apply Gomoku 
strategies and logic to make rational decisions. 
The research methods include enabling the 
model to "read the board," "understand the 
rules," "select strategies," and "evaluate posi-
tions," whil e enhancing its abilities through 
self-play and reinforcement learning. The re-
sults demonstrate that this approach signifi-
cantly improves the selection of move posi-
tions, resolves the issue of generating illegal 
positions, and reduces process time through 
parallel position evaluation. After extensive 
self-play training, the model's Gomoku-play-
ing capabilities have been notably enhanced. 1 
1 Introduction 
In recent years, large language models (LLMs) 
have made remarkable progress in the field of nat-
ural language processing (NLP), demonstrating 
their prowess in generation, comprehension, and 
reasoning across various tasks (Zhao et al., 2025). 
For instance, models like GPT 4 (OpenAI et al., 
2024), Gemini-2.0 (Team et al., 2024) , DeepSeek-
V3 (DeepSeek-AI et al., 2025), Llama3 (Grattafiori 
et al., 2024)  , Qwen2.5 (Qwen et al., 2025) et al. 
through pretraining and fine -tuning, can handle 
complex language tasks and deliver outstanding 
performance even with few or no samples. Moreo-
ver, LLMs have been widely applied in education 
(Wang et al., 2024), intelligent decision-making (Li 
 
1 https://github.com/stranger47MCI/LLM-Gomuku 
et al., 2025), and gaming (Hu et al., 2024), show-
casing their broad potential. In education, LLMs 
can act as intelligent agents to support personalized 
learning and enhance students' reading and writing 
skills. In intelligent decision-making, they can an-
alyze vast amounts of data to provide valuable sug-
gestions and solutions for decision -makers. In 
gaming, LLMs can generate engaging content and 
interactive experiences. 
 
However, despite their success in many tasks, ap-
plying LLMs to specific complex tasks remains 
challenging (Kaddour et al., 2023). For example, in 
the strategic game of Gomoku, effectively leverag-
ing LLMs for rational strategy planning and deci-
sion-making is an area worth exploring (Topsakal 
et al., 2024) . Gomoku, a classic strategic board 
game, is beloved for its simple rules and profound 
strategic depth (Piazzo et al., 2021) . Traditional 
search algorithms like exhaustive search perform 
poorly under limited computational resources, 
while machine learning -based methods, though 
powerful, suffer from low training and prediction 
efficiency (Xie et al., 2018). Therefore, integrating 
the strengths of LLMs with deep learning and rein-
forcement learning to design an efficient and accu-
rate Gomoku AI is an important direction for cur-
rent research. 
 
This study aims to develop a Gomoku AI system 
based on large language models enabling it to un-
derstand and apply Gomoku strategies and logic 
like human players, thereby making rational and ef-
fective decisions during games. The core of this re-
search lies in simulating the human learning pro-
cess of playing chess, with the key focus being 
“how to select appropriate strategies and analytical 
logic based on the current game situation.” 
 
LLM-Gomoku: A Large Language Model-Based System for Strategic  
Gomoku with Self-Play and Reinforcement Learning 
 
Hui Wang 
Peking University 
wanghui22@stu.pku.edu.cn

## PDF Page 2

2 
 
 
Firstly, the model is made to “read the board” by 
inputting the board information, enabling it to ac-
curately identify the current state of the board, in    
cluding the positions of both its own and the oppo-
nent's pieces, as well as the boundaries of the board. 
This provides the foundation for subsequent deci-
sion-making. Secondly, the model is taught to “un-
derstand the rules” by inputting the basic rules of 
Gomoku, such as the placement of pieces and the 
conditions for winning, ensuring that the model op-
erates according to the rules during the game. Next, 
the model is made to “learn chess strategies” by in-
putting a variety of different strategies, such as the 
first-move layout, defensive counterattack, and 
consecutive attack, allowing the model to flexibly 
apply corresponding strategies according to differ-
ent game situatio ns. Then, the model is made to 
“analyze the game situation” by inputting various 
analytical logics, such as judging the situation, 
speculating the opponent's intentions, and predict-
ing the next move, to cultivate the model's ability 
to analyze the game situation. After that, the model 
is made to “try playing chess” by engaging in self-
play (Zhang et al., 2025), accumulating experience 
and optimizing decisions through continuous game 
practice. Finally, the model's chess -playing level 
and strategy application ability are gradually im-
proved through “practical combat enhancement,” 
using reinforcement learning methods  (Ghasemi 
and Ebrahimi, 2024) to let the model continuously 
learn and progress in games with human players or 
other intelligent systems, ultimately achieving a 
high level of Gomoku playing ability. 
2 Relate Work 
The application of Large Language Models to gam-
ing has attracted significant research interest fol-
lowing recent model advancements. Parallel lines 
of investigation have emerged: one focusing on 
basic competency assessment through simple de-
terministic games like Tic-Tac-Toe (Topsakal et al., 
2024), another developing comprehensive frame-
works for evaluating strategic reasoning across di-
verse game-theoretic environments (Duan et al., 
2024). These studies collectively identify a con-
sistent performance dichotomy - LLMs exhibit par-
ticular difficulty with deterministic, complete -in-
formation games compared to probabilistic scenar-
ios, a finding especially relevant for complex strat-
egy games like Gomoku and central to our investi-
gation of reinforcement learning approaches for de-
cision-making enhancement. 
 
Theoretical examinations from game-theoretic per-
spectives have established foundational insights 
into LLMs' strategic rationality (Fan et al., 2023). 
Complementary empirical work has systematically 
documented the critical role of prompt engineering 
in shaping LLMs' game strategy processing and 
spatial reasoning capabilities  (Liga and Pasetto, 
2023), directly influencing our Gomoku prompt 
design methodology. Despite demonstrable pro-
gress in recent multi-game evaluations, a persistent 
performance gap remains between LLMs and hu-
man-level strategic reasoning  (Costarelli et al., 
2024). This limitation, highlighted in broader sur-
veys of LLM -based gaming agents, points to the 
Figure 1: Flowchart of the Overall Process of  LLM-Gomoku. 
Black Player
White Player
Strategy 
Selection
Position 
Scoring
Evaluator
Prompt
Winning Probability of 
Black：55%
Winning Probability of 
White：45%
0.55
0.45
Black Position
White Position
Reward
State
Action
Strategy 
Selection
Position 
Scoring
Action
State
Termination 
Check

## PDF Page 3

3 
 
 
necessity of developing more sophisticated frame-
works for in-game strategy learning and decision-
making processes (Hu et al., 2024). 
 
Our study builds on these findings, focusing on en-
hancing LLM performance in the complex strategy 
game of Gomoku through reinforcement learning. 
We aim to contribute new insights into leveraging 
LLMs for strategic game play and expand their po-
tential applications. 
3 Methods 
In this section, we first introduce the overall logic 
of the code implementation, which is primarily di-
vided into five aspects: 1) Prompt design, 2) strat-
egy and analytical logic selection, 3) local position 
evaluation, 4) self-play, and 5) reward model an d 
reinforcement learning. We then elaborate on the 
specific details of each component in turn. 
3.1 Prompt Design 
To enable large language models (LLMs) to more 
accurately simulate the decision-making process of 
human players in Gomoku, we designed a general-
purpose prompt template (Schulhoff et al., 2025). 
This template aims to replicate the thought process 
of human players during a game by incorporating 
key elements such as the current state of the board, 
the basic rules of Gomoku, chess strategies, and an-
alytical logic. The specific prompt template is 
shown in Figure 2. Through this approach, we hope 
that the language model can better understand and 
simulate the decision-making logic of human play-
ers, thereby making more rational and efficient 
move choices in Gomoku games.  
3.2 Strategy and Analytical Logic Selection 
In Gomoku games, human players often rely on 
chess strategies and game records to select moves 
with higher chances of winning, and they need to 
choose appropriate analytical methods to deter-
mine how to apply specific strategies. Inspired by 
this, our study aims to simulate the thought process 
of human players by collecting and learning com-
mon Gomoku strategies and analytical logics, so as 
to accurately select suitable strategies and logics 
for thinking when facing a game situation.  
 
Specifically, we have collected 52 common chess 
strategies, covering four key parts: basic tactics, de-
fensive strategies, offensive strategies, and opening 
methods. At the same time, we have also collected 
9 types of analytical logics, such as causal relation-
ships, conditional relationships, and comparative 
relationships. During the thinking process, the 
large language model will select one strategy and 
one logic from the collected ones for in- depth 
thinking. To further improve the accuracy of the 
large language model's analysis, we will also incor-
porate the rules of Gomoku and the specific infor-
mation of the current game situation into the think-
ing process prompt and output the most reasonable 
Figure 2: Prompt Template for Move Position 
Consideration. 
Prompt-1
"You are an outstanding Gomoku player. These are the basic rules of Gomoku: {rule}. Later, I 
will need your help to play Gomoku. 
I will be playing on a board of size { self.board_size}*{self.board_size}, and I will provide an 
array representing the state of the board from left to right, line by line, where { self.player_id } 
indicates my pieces, { -self.player_id } indicates my opponent's pieces, and 0 indicates empty spaces. 
Please use the {think} strategy to analyze the behavior of both me and my opponent, and use the 
{relationship} to understand the current situation. Please ensure not to place a piece on an already 
occupied position. Remember, only choose the one you consider the best from the { zero_position} 
positions!"
Figure 3: Flowchart of the Overall Process of Integrating Strategy and Analytical Logic Selection into 
the Thinking Process and Outputting the Move Position 
Large
Language Model
Gomoku Rules
Current Board 
Information
M * Chess-playing 
Strategies
N * Analytical 
Logics
You are an outstanding Gomoku
player. These are the basic rules of 
Gomoku: {rule}. Later, I will need 
your help to play Gomoku. I will 
be playing on a board of size 
{self.board_size}*{self.board_size}, 
···
Remember, only choose the one 
you consider the best from the 
{zero_position} positions!
Prompt
Current Move 
Position
random

## PDF Page 4

4 
 
 
move location. The specific process is shown in 
Figure 3.  
3.3 Local Position Evaluation 
During Gomoku games, large language models of-
ten encounter the issue of selecting illegal move 
positions, especially placing pieces on already oc-
cupied spots. To address this problem, common 
methods include repeatedly thinking until a legal 
position is found or incorporating illegal position 
information into the prompt in advance.  
Experimental results show that while these two 
methods can effectively alleviate the issue of se-
lecting illegal positions in the early stages of the 
game, they still fail to completely overcome this 
problem as the number of pieces on the board in-
creases. This leads to infinite loops in the thinking 
process and program crashes. 
 
To tackle this challenge, we have carefully de-
signed a local position evaluation method. This 
method evaluates each legal position among the 
candidate move positions and their local neighbors, 
precisely selecting the highest-scoring legal posi-
tion as the final move. Not only does this method 
fully utilize the thinking process, but it also effec-
tively ensures the legality of the final move posi-
tion. In practice, we consider the candidate move 
position and its first-order neighbors as positions to  
be evaluated. We first determine whether these po-
sitions are legal (if none are legal, we extend to sec-
ond-order neighbors, and so on). Then, we use the 
LLM to score each legal position. Ultimately, the 
highest-scoring legal position is determined as the 
final move. The detailed process of this method is 
shown in Figure 4 and Figure 5. 
3.4 Self-play 
Although a wide range of Gomoku strategies and 
analytical logics were collected in Section 2.2, it 
should be noted that there are contradictions be-
tween these strategies and analytical logics, or 
some strategies are only applicable to specific 
game situations. Therefore, how to accurately se-
lect the most appropriate strategy and analytical 
logic based on the current game situation has be-
come a crucial issue. Taking the chess- playing 
methods of machine learning models such as Al-
phaGo (Silver et al., 2016) , AlphaGo-Zero (Silver 
et al., 2017)  or AlphaZero (Silver et al., 2018) as 
an example, they usually use the Self-Play method, 
that is, the model plays games continuously with 
another instance of itself, and uses the final game 
results to improve the model's chess-playing level. 
In this process, the reward for the winner is set to 
10, the reward for the loser is -10, and the reward 
for a draw is 0.  
 
Drawing on this idea, our study adopts the method 
of self-play to exercise and improve the ability to 
select strategies and analytical logics in continuous 
practical combat, so as to achieve the goal of accu-
rately selecting the optimal strategy and corre-
sponding analytical logic for the current game situ-
ation. In the specific implementation, our study sets 
up two player Agents, representing black and white 
pieces respectively. Both use the same strategy se-
lection model to choose strategies and analytical 
logics for their respective game situations, and con-
tinue to play alternately until the game ends. 
Figure 4: Schematic Diagram of Local Position 
Move Position
3 4
7
 6
8 8 9
Move Position
Ineligible Position
Figure 5: Flowchart of the Overall Process for Local Position Scoring. 
Large
Language 
Model
You are an outstanding Gomoku
player. These are the basic rules of 
Gomoku: {rule}. Later, I will need 
your help to play Gomoku. I will be 
playing on a board of size 
{self.board_size}*{self.board_size},
···
Rate this move on a scale from 0 to 
10 (integer), and return the score.
Score of the 
Position
【(3,3),(3,4),(4,3),(4,5),(5,3),(5,4),(5,5)】 【3,4,7,6,8,8,9】

## PDF Page 5

5 
 
 
3.5 Reinforcement Learning 
Unlike conventional reinforcement learning  mod-
els (Sutton and Barto, 1998), using language mod-
els for playing chess requires a significant amount 
of time to complete an entire game, from the begin-
ning to the end. This greatly slows down the effi-
ciency of improving the chess -playing ability. To 
address this issue, our study aims to introduce per-
turn rewards in the middle of the game. Specifically, 
we designed a dedicated Agent for evaluating the 
game situation. This Agent assesses the two players 
in the current game, provides the win rate for each 
player, and uses these win rates as rewards to up-
date the strategy selection model. 
 
In this study, we employ a Deep Q-Network (Mnih 
et al., 2015)  to conduct reinforcement learning 
training during continuous gameplay. The goal is to 
obtain the action values for each game situation, 
thereby selecting the optimal strategy and analyti-
cal logic. Specifically, s represents the board state 
before making a move, a represents the strategy ac-
tion chosen by the Agent, r represents the reward 
obtained for that move, Q represents the action 
value function, and θ represents the network pa-
rameters. The detailed process is shown in Figure 
4. The specific network st ructure consists of a 
three-layer MLP. The input size is 1515 (all posi-
tions on the board), and the output size is 529 (the 
combination of strategies and analytical logics). 
4 Experiment 
4.1 Parallel Position Evaluation 
In Section 3 .3, the local position evaluation re-
quires scoring each legal position among the can-
didate move positions and their local neighbors one 
by one, which is usually very time -consuming, 
with an average speed of only "150 seconds per 
move," slowing down the rei nforcement learning 
process. To tackle this challenge, we have carefully 
designed a parallel framework to achieve parallel 
scoring of all legal positions in all local areas. Spe-
cifically, we use Ray (Moritz et al., 2018) to build 
the parallel framework and assign a separate large 
language model to each position for position eval-
uation. These models operate independently and 
synchronously. Finally, we aggregate and sort the 
results output by each model and select the position 
with the highest score as the final move. 
4.2 State-Action-Reward Database 
In the process of conducting Gomoku research us-
ing language models, to enhance the model's chess-
playing ability through multiple self-play sessions, 
it is necessary to frequently and concurrently call 
Deepseek-v2.5 API (DeepSeek-AI et al., 2024; 
DeepSeek-AI et al., 2025) . However, in practice, 
due to the instability of API calls, the program often 
stops unexpectedly halfway, not only interrupting 
the self-play process but also causing the loss of all 
valuable information from the previously com-
pleted rollout process. This forces researchers to re-
start the program and begin the self -play from 
scratch, significantly reducing research efficiency 
and increasing research costs. 
 
To address this thorny issue and avoid the loss of 
information due to mid -process interruptions, we 
have carefully designed and implemented an inno-
vative architecture. The core functionality of this 
architecture is the ability to save and load “state-
action-reward” pairs generated during all com-
pleted rollouts in real-time and accurately, system-
atically storing them in a specially constructed da-
tabase. This database not only serves as an infor-
mation repository, completely recording the key 
data of each self-play process, but also offers high 
flexibility and practicality for standalone model re-
training. Through this approach, even if an unex-
pected interruption occurs during the API call, re-
searchers can quickly restore the previous state 
Figure 6: Visualization results of four consecutive moves in a particular game.

## PDF Page 6

6 
 
 
from the database and seamlessly continue the self-
play and model training, thereby greatly improving 
the continuity and efficiency of research and ensur-
ing the stable progress of the research work. 
4.3 Visualization Module 
To present the decision-making process of the lan-
guage model in Gomoku games and its interaction 
with human players in a more intuitive, clear, and 
understandable manner, we have designed and 
added a dedicated visualization module. This mod-
ule adopts a dis play format similar to that of the 
classic Gomoku game, vividly and graphically vis-
ualizing every detail of the gameplay and human-
computer interaction. Through this module, ob-
servers can clearly see the position of each move, 
the strategy selection, and the dynamic changes in 
the situation, thereby gaining a deeper understand-
ing of the decision- making logic and gameplay 
strategy of the language model. The specific visu-
alization results are shown in Figure 6. 
4.4 Results 
Through the refined strategy and analytical logic 
selection mechanism, the language model has 
achieved significant success in selecting move po-
sitions in Gomoku. Compared with Zero -shot 
(Wang et al., 2019) , Few-shot (Brown et al., 2020), 
or direct Chain of Thought (Chu et al., 2023) meth-
ods, its performance has been notably improved. 
Moreover, the local position evaluation module in-
troduced in this study has fundamentally solved the 
problem of the language model frequently output-
ting illegal positions during gameplay, which used 
to p revent the game from proceeding normally. 
This enables the language model to conduct self -
play smoothly. In addition, by employing parallel 
position evaluation technology, the average speed 
of the entire process has been dramatically reduced 
from "150 seconds per move" to "28 seconds per 
move," achieving a leap of about 5 times in speed 
while ensuring stable performance. In the experi-
mental part, this study fully utilized the powerful 
computing capability of 24 CPU cores and con-
ducted 1,046 self-play games to train the Deep Q-
Network. After such large-scale training, the mod-
el's Gomoku-playing ability has made a qualitative 
leap compared with the untrained state. Its deci-
sions are more precise, and its gameplay level has 
been significantly enhanced, fully de monstrating 
the effectiveness and practicality of the methods in 
this study. 
4.5 Performance Evaluation 
To reasonably evaluate the performance of the lan-
guage model in Gomoku as presented in this study, 
we employed two evaluation methods: human 
qualitative assessment and survival step evaluation 
against AlphaZero. 
 
Human Qualitative Assessment     This primarily 
relies on the subjective evaluation of human play-
ers regarding the model's chess strategies, decision-
making rationality, and overall performance. This 
method can intuitively reflect the model's game-
play level from the perspective of human players. 
 
Quantitative Assessment    This is conducted by 
having the model play against AlphaZero (a model 
obtained from existing research) and recording the 
number of steps the model survives in each game 
to measure its performance. A total of eight games 
were played to ensure the reliability of the evalua-
tion results. This quantitative method can objec-
tively reflect the model's durability and competi-
tiveness in actual gameplay. 
Table1: Qualitative and Quantitative Evaluation Results of Different Methods. 
Average Survival Steps 
Against AlphaZero
Human-Assessed Playing 
Level
Smooth Game Completion 
CapabilityMethods
-Very PoorNoZero-shot
5Very PoorNoFew-shot(3)
6PoorNoChain-of-thought
7PoorNoRandom Strategy Selection
7PoorYesLocal Position Scoring
9PoorYes100 Episodes of Training
11AverageYes500 Episodes of Training
12AverageYes1000 Episodes of Training

## PDF Page 7

7 
 
 
 
The detailed evaluation results are shown in Table 
1. 
5 Discussion 
Although the method presented in this study has 
successfully enabled the use of language models to 
play Gomoku and trained a Gomoku player of a 
certain level through reinforcement learning, there 
are still some pressing issues that need to be ad-
dressed. First, the self-play process is too time-con-
suming, which makes it difficult for the model to 
quickly grasp some basic chess rules and requires 
a large number of games to gradually improve its 
playing ability. Second, in the selection of strate-
gies and analytical logics, in order to simplify the 
reasoning process, this study only selects one strat-
egy and one analytical logic for thinking each time, 
which to some extent limits the comprehensiveness 
and depth of the model's game analysis. 
 
In future research, we plan to adopt a combination 
of multiple sets of "strategies + analytical logics" 
to more comprehensively evaluate and select the 
best chess strategies. In addition, we will explore 
the use of advanced deep reinforcement learning 
models such as Deep Deterministic Policy Gradi-
ent (Lillicrap et al., 2019), or the use of multi-agent 
systems (Albrecht et al., 2024), to further enhance 
the model's thinking ability in complex game situ-
ations. At the same time, we will also try to use the 
results of AlphaZero to guide the language model 
to think in the direction of the most correct move  
(Tie et al., 2025), thereby accelerating the speed of 
model capability improvement. In addition, we will 
also explore the use of state-of-the-art large vision-
language models (Wang et al., 2025) to further en-
hance the model's performance. 
6 Conclusion 
This study successfully developed a Gomoku AI 
system based on LLMs. By enabling the model to 
understand the board and rules, learn strategies, an-
alyze situations, select strategies, evaluate posi-
tions, and using self-play and reinforcement learn-
ing, the mo del can make decisions like human 
players. The system effectively resolves illegal 
move outputs, significantly enhancing decision-
making speed and gameplay level. This study pro-
vides new insights for using LLMs in complex stra-
tegic games and expands their application possibil-
ities in gaming. Future work will focus on optimiz-
ing the system through multi -strategy combina-
tions, advanced reinforcement learning models, 
and leveraging AlphaZero results to achieve higher 
Gomoku playing ability. 
Acknowledgments 
This study was completed as the final project for 
the course on Deep Reinforcement Learning Meth-
ods (PKU-08403574) at Peking University. I would 
like to express my sincere gratitude to Professor 
Xinggong Zhang from Wangxuan Institute of 
Computer Technology, Peking Univeristy, for his 
guidance. 
References  
Tom B. Brown, Benjamin Mann, Nick Ryder, Mela-
nie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind 
Neelakantan, Pranav Shyam, Girish Sastry, Amanda 
Askell, Sandhini Agarwal, Ariel Herbert-Voss, 
Gretchen Krueger, Tom Henighan, Rewon Child, Ad-
itya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens 
Winter, et al. 2020. Language Models are Few-Shot 
Learners. arXiv:2005.14165 [cs]. 
Zheng Chu, Jingchang Chen, Qianglong Chen, Wei-
jiang Yu, Tao He, Haotian Wang, Weihua Peng, Ming 
Liu, Bing Qin, and Ting Liu. 2023. A Survey of 
Chain of Thought Reasoning: Advances, Frontiers 
and Future. arXiv:2309.15402 [cs]. 
Anthony Costarelli, Mat Allen, Roman Hauksson, 
Grace Sodunke, Suhas Hariharan, Carlson Cheng, 
Wenjie Li, Joshua Clymer, and Arjun Yadav. 2024. 
GameBench: Evaluating Strategic Reasoning Abilities 
of LLM Agents. arXiv:2406.06613 [cs]. 
DeepSeek-AI, Aixin Liu, Bei Feng, Bin Wang, 
Bingxuan Wang, Bo Liu, Chenggang Zhao, Chengqi 
Dengr, Chong Ruan, Damai Dai, Daya Guo, Dejian 
Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, 
Fuli Luo, Guangbo Hao, Guanting Chen, et al. 2024. 
DeepSeek-V2: A Strong, Economical, and Efficient 
Mixture-of-Experts Language Model. 
arXiv:2405.04434 [cs]. 
DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, 
Bingxuan Wang, Bochao Wu, Chengda Lu, Cheng-
gang Zhao, Chengqi Deng, Chenyu Zhang, Chong 
Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli 
Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong 
Dai, et al. 2025. DeepSeek-V3 Technical Report. 
arXiv:2412.19437 [cs]. 
Jinhao Duan, Renming Zhang, James Diffenderfer, 
Bhavya Kailkhura, Lichao Sun, Elias Stengel-Eskin,

## PDF Page 8

8 
 
 
Mohit Bansal, Tianlong Chen, and Kaidi Xu. 2024. 
GTBench: Uncovering the Strategic Reasoning Limi-
tations of LLMs via Game-Theoretic Evaluations. 
arXiv:2402.12348 [cs]. 
Caoyun Fan, Jindou Chen, Yaohui Jin, and Hao He. 
2023. Can Large Language Models Serve as Rational 
Players in Game Theory? A Systematic Analysis. 
arXiv:2312.05488 [cs]. 
Majid Ghasemi and Dariush Ebrahimi. 2024. Intro-
duction to Reinforcement Learning. 
arXiv:2408.07712 [cs]. 
Aaron Grattafiori, Abhimanyu Dubey, Abhinav 
Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad 
Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schel-
ten, Alex Vaughan, Amy Yang, Angela Fan, Anirudh 
Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, 
Archie Sravankumar, Artem Korenev, Arthur 
Hinsvark, et al. 2024. The Llama 3 Herd of Models. 
arXiv:2407.21783 [cs]. 
Sihao Hu, Tiansheng Huang, Fatih Ilhan, Selim 
Tekin, Gaowen Liu, Ramana Kompella, and Ling Liu. 
2024. A Survey on Large Language Model-Based 
Game Agents. arXiv:2404.02039 [cs]. 
Jean Kaddour, Joshua Harris, Maximilian Mozes, 
Herbie Bradley, Roberta Raileanu, and Robert 
McHardy. 2023. Challenges and Applications of 
Large Language Models. arXiv:2307.10169 [cs]. 
Zhong-Zhi Li, Duzhen Zhang, Ming-Liang Zhang, 
Jiaxin Zhang, Zengyan Liu, Yuxuan Yao, Haotian Xu, 
Junhao Zheng, Pei-Jie Wang, Xiuyi Chen, Yingying 
Zhang, Fei Yin, Jiahua Dong, Zhijiang Guo, Le Song, 
and Cheng-Lin Liu. 2025. From System 1 to System 
2: A Survey of Reasoning Large Language Models. 
arXiv:2502.17419 [cs]. 
Davide Liga and Luca Pasetto. 2023. Testing spatial 
reasoning of Large Language Models: the case of tic-
tac-toe. In pages 64–79, Roma, Italy. 
Timothy P. Lillicrap, Jonathan J. Hunt, Alexander 
Pritzel, Nicolas Heess, Tom Erez, Yuval Tassa, David 
Silver, and Daan Wierstra. 2019. Continuous control 
with deep reinforcement learning. arXiv:1509.02971 
[cs]. 
Volodymyr Mnih, Koray Kavukcuoglu, David Silver, 
Andrei A. Rusu, Joel Veness, Marc G. Bellemare, 
Alex Graves, Martin Riedmiller, Andreas K. 
Fidjeland, Georg Ostrovski, Stig Petersen, Charles 
Beattie, Amir Sadik, Ioannis Antonoglou, Helen 
King, Dharshan Kumaran, Daan Wierstra, Shane 
Legg, and Demis Hassabis. 2015. Human-level con-
trol through deep reinforcement learning. Nature, 
518(7540):529–533. 
Philipp Moritz, Robert Nishihara, Stephanie Wang, 
Alexey Tumanov, Richard Liaw, Eric Liang, Melih 
Elibol, Zongheng Yang, William Paul, Michael I. Jor-
dan, and Ion Stoica. 2018. Ray: A Distributed Frame-
work for Emerging AI Applications. 
arXiv:1712.05889 [cs]. 
OpenAI, Josh Achiam, Steven Adler, Sandhini 
Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni 
Aleman, Diogo Almeida, Janko Altenschmidt, Sam 
Altman, Shyamal Anadkat, Red Avila, Igor Babusch-
kin, Suchir Balaji, Valerie Balcom, Paul Baltescu, 
Haiming Bao, Mohammad Bavarian, Jeff Belgum, et 
al. 2024. GPT-4 Technical Report. arXiv:2303.08774 
[cs]. 
Lorenzo Piazzo, Michele Scarpiniti, and Enzo Bac-
carelli. 2021. Gomoku: analysis of the game and of 
the player Wine. arXiv:2111.01016 [cs]. 
Qwen, An Yang, Baosong Yang, Beichen Zhang, Bin-
yuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Day-
iheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian 
Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, 
Jiaxi Yang, Jingren Zhou, Junyang Lin, et al. 2025. 
Qwen2.5 Technical Report. arXiv:2412.15115 [cs]. 
Sander Schulhoff, Michael Ilie, Nishant Balepur, 
Konstantine Kahadze, Amanda Liu, Chenglei Si, Yin-
heng Li, Aayush Gupta, HyoJung Han, Sevien 
Schulhoff, Pranav Sandeep Dulepet, Saurav Vidy-
adhara, Dayeon Ki, Sweta Agrawal, Chau Pham, Ger-
son Kroiz, Feileen Li, Hudson Tao, Ashay Srivastava, 
et al. 2025. The Prompt Report: A Systematic Survey 
of Prompt Engineering Techniques. 
arXiv:2406.06608 [cs]. 
David Silver, Aja Huang, Chris J. Maddison, Arthur 
Guez, Laurent Sifre, George Van Den Driessche, Jul-
ian Schrittwieser, Ioannis Antonoglou, Veda Pan-
neershelvam, Marc Lanctot, Sander Dieleman, 
Dominik Grewe, John Nham, Nal Kalchbrenner, Ilya 
Sutskever, Timothy Lillicrap, Madeleine Leach, 
Koray Kavukcuoglu, Thore Graepel, et al. 2016. Mas-
tering the game of Go with deep neural networks and 
tree search. Nature, 529(7587):484–489. 
David Silver, Julian Schrittwieser, Karen Simonyan, 
Ioannis Antonoglou, Aja Huang, Arthur Guez, 
Thomas Hubert, Lucas Baker, Matthew Lai, Adrian 
Bolton, Yutian Chen, Timothy Lillicrap, Fan Hui, 
Laurent Sifre, George Van Den Driessche, Thore 
Graepel, and Demis Hassabis. 2017. Mastering the 
game of Go without human knowledge. Nature, 
550(7676):354–359. 
R.S. Sutton and A.G. Barto. 1998. Reinforcement 
Learning: An Introduction. IEEE Transactions on 
Neural Networks, 9(5):1054–1054.

## PDF Page 9

9 
 
 
 
Gemini Team, Rohan Anil, Sebastian Borgeaud, Jean-
Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan 
Schalkwyk, Andrew M. Dai, Anja Hauth, Katie Milli-
can, David Silver, Melvin Johnson, Ioannis Antono-
glou, Julian Schrittwieser, Amelia Glaese, Jilin Chen, 
Emily Pitler, Timothy Lillicrap, Angeliki Lazaridou, 
et al. 2024. Gemini: A Family of Highly Capable 
Multimodal Models. arXiv:2312.11805 [cs]. 
Guiyao Tie, Zeli Zhao, Dingjie Song, Fuyang Wei, 
Rong Zhou, Yurou Dai, Wen Yin, Zhejian Yang, 
Jiangyue Yan, Yao Su, Zhenhan Dai, Yifeng Xie, Yi-
han Cao, Lichao Sun, Pan Zhou, Lifang He, Hechang 
Chen, Yu Zhang, Qingsong Wen, et al. 2025. A Sur-
vey on Post-training of Large Language Models. 
arXiv:2503.06072 [cs]. 
Oguzhan Topsakal, Colby Jacob Edell, and Jackson 
Bailey Harper. 2024. Evaluating Large Language 
Models with Grid-Based Game Competitions: An Ex-
tensible LLM Benchmark and Leaderboard. 
arXiv:2407.07796 [cs]. 
Shen Wang, Tianlong Xu, Hang Li, Chaoli Zhang, 
Joleen Liang, Jiliang Tang, Philip S. Yu, and Qing-
song Wen. 2024. Large Language Models for Educa-
tion: A Survey and Outlook. arXiv:2403.18105 [cs]. 
Wei Wang, Vincent W. Zheng, Han Yu, and Chunyan 
Miao. 2019. A Survey of Zero-Shot Learning: Set-
tings, Methods, and Applications. ACM Transactions 
on Intelligent Systems and Technology, 10(2):1–37. 
Xinyu Wang, Bohan Zhuang, and Qi Wu. 2025. Are 
Large Vision Language Models Good Game Players? 
arXiv:2503.02358 [cs]. 
Zheng Xie, XingYu Fu, and JinYuan Yu. 2018. Al-
phaGomoku: An AlphaGo-based Gomoku Artificial 
Intelligence using Curriculum Learning. 
arXiv:1809.10595 [cs]. 
Ruize Zhang, Zelai Xu, Chengdong Ma, Chao Yu, 
Wei-Wei Tu, Wenhao Tang, Shiyu Huang, Deheng 
Ye, Wenbo Ding, Yaodong Yang, and Yu Wang. 
2025. A Survey on Self-play Methods in Reinforce-
ment Learning. arXiv:2408.01072 [cs]. 
Wayne Xin Zhao, Kun Zhou, Junyi Li, Tianyi Tang, 
Xiaolei Wang, Yupeng Hou, Yingqian Min, Beichen 
Zhang, Junjie Zhang, Zican Dong, Yifan Du, Chen 
Yang, Yushuo Chen, Zhipeng Chen, Jinhao Jiang, 
Ruiyang Ren, Yifan Li, Xinyu Tang, Zikang Liu, et 
al. 2025. A Survey of Large Language Models. 
arXiv:2303.18223 [cs].
