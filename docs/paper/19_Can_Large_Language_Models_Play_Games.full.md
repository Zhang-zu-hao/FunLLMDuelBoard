# Can Large Language Models Play Games? A Case Study of A Self-Play Approach

Source: https://arxiv.org/abs/2403.05632v1

Local PDF: [19_Can_Large_Language_Models_Play_Games.pdf](19_Can_Large_Language_Models_Play_Games.pdf)

This is automatically extracted PDF text, not an author-provided Markdown version. Reading order, equations, tables, ligatures, and figures may be imperfect. Use the original PDF for authoritative content and pagination.

## PDF Page 1

Can Large Language Models Play Games? A Case Study of A
Self-Play Approach
Hongyi Guo ∗ Zhihan Liu † Yufeng Zhang‡ Zhaoran Wang§
March 12, 2024
Abstract
Large Language Models (LLMs) harness extensive data from the Internet, storing a
broad spectrum of prior knowledge. While LLMs have proven beneficial as decision-making
aids, their reliability is hampered by limitations in reasoning, hallucination phenomenon,
and so on. On the other hand, Monte-Carlo Tree Search (MCTS) is a heuristic search
algorithm that provides reliable decision-making solutions, achieved through recursive
rollouts and self-play. However, the effectiveness of MCTS relies heavily on heuristic
pruning and external value functions, particularly in complex decision scenarios. This
work introduces an innovative approach that bolsters LLMs with MCTS self-play to
efficiently resolve deterministic turn-based zero-sum games (DTZG), such as chess and
go, without the need for additional training. Specifically, we utilize LLMs as both action
pruners and proxies for value functions without the need for additional training. We
theoretically prove that the suboptimality of the estimated value in our proposed method
scales with eO

| eA|√
N +ϵpruner +ϵcritic

, whereN is the number of simulations,|eA| is the
cardinality of the pruned action space by LLM, andϵpruner and ϵcritic quantify the errors
incurred by adopting LLMs as action space pruner and value function proxy, respectively.
Our experiments in chess and go demonstrate the capability of our method to address
challenges beyond the scope of MCTS and improve the performance of the directly
application of LLMs.
∗Northwestern University. hongyiguo2025@u.northwestern.edu.
†Northwestern University. zhihanliu2027@u.northwestern.edu.
‡ByteDance Inc. yufengzhang.ai@gmail.com.
§Northwestern University. zhaoranwang@gmail.com.
1
arXiv:2403.05632v1  [cs.AI]  8 Mar 2024

## PDF Page 2

1 Introduction
Large Language Models (LLMs) like GPT-4 (Achiam et al., 2023) have revolutionized the way we
interact with artificial intelligence by utilizing massive datasets sourced from the internet. These
models store a vast repository of knowledge covering a wide array of subjects, making them invaluable
tools for aiding users in various decision-making scenarios. Unlike traditional algorithms, LLMs can
process and interpret complex data, providing nuanced insights and solutions for decision making.
Nonetheless, the reliability of LLMs is compromised by issues such as limited reasoning capacity
(Huang and Chang, 2022; Berglund et al., 2023), tendency to produce incorrect or “hallucinated”
information (Huang et al., 2023; Zhang et al., 2023), etc. Consequently, the development of a
dependable LLM-based agent remains a significant and ongoing challenge in the field. We consider
turn-based zero-sum games as our testbed due to its inherent complexity which surpasses conventional
single-LLM-agent testing environments such as Shridhar et al. (2020); Yao et al. (2023), and also
because the evaluation in games is clear and straightforward.
Monte-Carlo Tree Search (MCTS) (Kocsis and Szepesvári, 2006; Coulom, 2006) is a pivotal
decision-making algorithm commonly used in game theory and artificial intelligence. It is particularly
noted for its application in board games like chess and Go. MCTS operates by systematically
exploring potential moves in a game tree through recursive rolling out and self-play, employing a
blend of deterministic and probabilistic methods. Despite its effectiveness, MCTS faces limitations
due to its dependency on heuristic pruning strategies (Champandard, 2014; Schaeffer, 1989) and
external value functions (Baier and Winands, 2012). These dependencies may restrict MCTS’s
efficiency, particularly in intricate decision-making contexts.
In this study, we explore the integration of LLMs with MCTS self-play, utilizing LLMs to enhance
the MCTS framework in two key ways. Firstly, LLMs serve as action pruners, accelerating the
self-play process by reducing the number of possible rollouts. Secondly, they function as proxies for
value functions, which becomes crucial in evaluating potential outcomes when the rollouts reach
their maximum depth. This hybrid approach combines the advantages of both LLMs and MCTS. By
incorporating LLMs, we significantly increase the efficiency of MCTS self-play, effectively reducing
the width and depth of the search tree. Moreover, this method bolsters the performance of LLMs
by leveraging MCTS’s strategic planning capabilities, which helps in selecting the most effective
solution from the options proposed by the LLMs.
Recently, researchers at DeepMind trained a 270M parameter transformer model using supervised
learning on a dataset comprising 10 million chess games annotated with a professional chess engine.
The resulting Language Learning Model (LLM) achieved grandmaster-level performance without
2

## PDF Page 3

employing any searching techniques (Ruoss et al., 2024). Our work diverges in an orthogonal
direction. We aim to construct a decision-making agent using readily available LLM products such
as gpt-4 and gpt-3.5-turbo-instruct supplemented with searching methodologies to enhance
performance. Our approach is applicable to a wide array of decision-making problems necessitating
prior knowledge and seamlessly transfers to other tasks without the need for additional training
efforts.
We conduct a detailed theoretical analysis of our algorithm, focusing on the suboptimality of
the estimated value. The suboptimality is decomposed into two main components: the discrepancy
between our value function and the optimal value function within the context of the pruned action
space, and the gap between the optimal value function with respect to the pruned action space and
the full action space. We prove that the suboptimality of the estimated value in our proposed method
scales with eO

| eA|√
N +ϵpruner +ϵcritic

, whereN is the number of simulations,|eA| is the cardinality of
the pruned action space by LLMs, andϵpruner and ϵcritic quantify the errors incurred by adopting
LLMs as action space pruner and value function proxy, respectively. This formula highlights the
impact of the number of simulations and using LLMs as pruner and critic on the precision of our
value estimation.
Our experiments on this proposed method produce encouraging outcomes. We conduct experi-
ments across three scenarios:(1) Chess puzzle: figuring out a mating sequence of varying lengths;
(2) MiniGo: playing Go game on a reduced5× 5 board; (3) Chess: playing as the white player
with the initiative in a standard chess game. In all three settings, our method outperforms the
standalone use of LLMs and traditional MCTS self-play, showcasing a superior capability to tackle
these challenges. These results indicate that the integration of LLMs with MCTS could mark a
considerable advancement in artificial intelligence research, especially in fields that require strategic
decision-making and game theory insights.
In summary, our contributions are threefold:
1. We provide a novel approach that synergizes LLM and MCTS self-play in turn-based zero-sum
games. In this methodology, LLMs are utilized both as action pruners and value function
proxies, enhancing the efficiency and effectiveness of both LLMs and MCTS.
2. We give a theoretical analysis of our algorithm and provide a sublinear suboptimality rate
guarantee up to errors incurred by pruning the action space via LLMs and using LLMs as
critic.
3. We validate our approach through experiments in three different contexts: chess puzzles,
MiniGo, and standard chess games. These experiments reveal that our method surpasses the
3

## PDF Page 4

performance of both standalone LLMs and conventional MCTS in solving these problems,
indicating its superior problem-solving capabilities.
2 Related Work
LLM Agent Recently, through the acquisition of vast amounts of web knowledge, large language
models (LLMs) have demonstrated remarkable potential in achieving human-level intelligence. This
has sparked an upsurge in studies investigating LLM-based autonomous agents. Recent work like
ToT (Yao et al., 2023), RAP (Hao et al., 2023), and RAFA (Liu et al., 2023) aim to augment the
reasoning capabilities of LLMs by utilizing tree-search algorithms to guide multi-step reasoning.
TS-LLM (Feng et al., 2023b) illustrates how tree-search with a learned value function can guide
LLMs’ decoding ability.
The LLM Agents for games are of our particular interest. Akata et al. (2023); Mao et al. (2023)
evaluate how LLMs solve different game theory problems. ChessGPT (Feng et al., 2023a) collects
large-scale game and language dataset related to chess. Leveraging the dataset, they develop a gpt
models specifically for chess, integrating policy learning and language modeling. Recently, DeepMind
trains a 270M parameter transformer model with supervised learning on a dataset of 10 million chess
games annotated by Stockfish 16 engine. The trained LLM achieves grand-master level performance
(Ruoss et al., 2024).
Monte-Carlo Tree Search (MCTS)Monte Carlo Tree Search (MCTS) is a decision-making
algorithm that consists in searching combinatorial spaces represented by trees. MCTS has been
originally proposed in the work by Kocsis and Szepesvári (2006) and Coulom (2006), as an algorithm
for making computer players in Go. We survey the works related to action reduction and UCT
(Upper Confidence Bounds for Tree) alternatives.
In the expansion phase, the MCTS algorithm adds new nodes into the tree for states resulting
after performing an action in the game. For many problems, the number of possible actions can be
too high. To address this problem, heuristic move pruning strategy can be applied to reduce the
action space, such as alpha-beta pruning (Schaeffer, 1989) and its variants (Pearl, 1980; Kishimoto
and Schaeffer, 2002). Another basic techniques of heuristic action reduction is Beam Search (Lowerre
and Reddy, 1976). It determines the most promising states using an estimated heuristic. These
states are then considered in a further expansion phase, whereas the other ones get permanently
pruned. BMCTS (Baier and Winands, 2012) combines Beam Search with MCTS. Other variants can
be found in Pepels and Winands (2012); Soemers et al. (2016); Zhou et al. (2018). Game specified
4

## PDF Page 5

heuristic pruning is also common in the literature for Lords of War (Sephton et al., 2014), Starcraft
(Churchill and Buro, 2013; Justesen et al., 2014), etc.
Following the insights from stochastic multi-arm bandit (MAB) literature (Agrawal, 1995; Auer
et al., 2002), the Upper Confidence Bound for Trees (UCT) in prior works utilizes logarithmic bonus
term for balancing exploration and exploitation within the tree-based search. In effect, such an
approach assumes that the regret of the underlying recursively dependent non-stationary MABs
concentrates around their mean exponentially in the number of steps, which is unlikely to hold as
pointed out in (Audibert et al., 2009), even for stationary MABs. This gap is filled by (Shah et al.,
2020) which stablishes that the MCTS with appropriate polynomial rather than logarithmic bonus
term in UCB provides an approximate value function for a given state with enough simulations. This
coincides with the empirically successful AlphaGo (Silver et al., 2017) that also utilizes a polynomial
form of UCB.
3 Preliminary
3.1 Deterministic Turn-based Zero-Sum Two-Player Game (DTZG).
We consider a deterministic turn-based zero-sum two-player game (DTZG), denoted as a tuple
(S,A,R,γ ), a tuple consist of state spaceS, action spaceA, reward functionR, and a discount
factor γ. We assume the action space is finite and consider the reward function to be stochastic for
generality. Two players, a max player and a min player take turns to act. Without loss of generality,
we assume the player who takes the initiative is the max player. We usea andb to denote the action
of the max player and the min player, and denote their policy asµ :S→P (A) and ν :S→P (A),
respectively, whereP(X ) denote the set of distributions on any setX. We define the state as the
concatenation of the action sequence by both players from the beginning of the game such that
sh =a0◦b0◦a1◦b1◦···◦ ah−1◦bh−1. (3.1)
Suppose the current state iss and it’s the max player’s turn. The max player takes an action
a∼µ(s) and receives a rewardR(s,a ). By our notation in(3.1), the next state is the concatenation
of the current state and the action made by the max player, i.e.,s′ =s◦a. The min player then
takes an actionb∼ν(s′) and receives a rewardR(s′,b ). We denote by
r(s,a,b ) =R(s,a ) +R(s◦a,b ) (3.2)
5

## PDF Page 6

the total reward of the max player and the min player after they both take an action. Then, the
goal of the max (min) player is to maximize (minimize) the following accumulated reward,
Vµ,ν(s) = Eµ,ν
"∞X
h=0
γhr(sh,ah,bh)
s0 =s
#
, (3.3)
where γ∈ [0, 1) is the discount factor.
The Nash equilibrium policy(µ⋆,ν⋆) in the DTZG satisfiesVµ⋆,ν⋆
(s) = maxµ minνVµ,ν(s) =
minµ maxνVµ,ν(s). Since min maxis a contraction operator andγ∈ [0, 1), we know there exists an
optimal value functionV⋆ for the following minimax optimal Bellman equation
V⋆(s) = max
a∈A
min
b∈A

E

r(s,a,b )

+γ·V⋆(s◦a◦b)

. (3.4)
We introduce the concept ofhalf-step to handle the status where the max player has made a move
but the min player has not. For any steph∈ N, we denote
sh+1/2 =sh◦ah, a h+1/2 =bh.
With the concept of half-step, we defineV⋆
1/2 by
V⋆
1/2(s) = min
b∈A

E

R(s,b )

+γ·V⋆(s◦b)

. (3.5)
Combining (3.2), (3.4) and (3.5), we further define
V⋆
0 (s) :=V⋆(s) = max
a∈A

E

R(s,a )

+V⋆
1/2(s◦a)

. (3.6)
Hence, by(3.5) and (3.6), we show that any DTZG can be reduced to a composition of two single-
agent MDPs, which enables us to design the corresponding Monte Carlo Tree Search (MCTS)
algorithms for DTZG.
3.2 Monte Carlo Tree Search (MCTS)
Monte Carlo Tree Search (MCTS) is a heuristic search algorithm for decision processes. The
aforementioned DTZG forms a game tree. MCTS expands the search tree based on random sampling
in the game tree. The application of MCTS in games is based on self-play and rollouts. In each
rollout, the game is played out to the end by selecting moves at random. The final game result of
each rollout is then used to weight the nodes in the game tree so that better nodes are more likely
6

## PDF Page 7

to be chosen in future rollouts. Each round of MCTS consists of four steps:
(1) Selection: Start from the root node and select successive child nodes until a leaf node is
reached.
(2) Expansion: Unless the game is done, create child nodes and choose from one of them. Child
nodes are valid moves from the game position.
(3) Rollout: Complete one random rollout from the child node by choosing random moves until
the game is decided.
(4) Back-propagation: Use the result of the rollout to update information in the nodes on the
path froms0 to sh.
The main difficulty in selecting child nodes is maintaining a balance between the exploitation of
nodes with high value and the exploration of moves with few simulations. Following the insights
from stochastic multi-arm bandit (MAB) literature, the Upper Confidence Bound for Trees (UCT) in
prior works adds a logarithmic bonus term such asc
q
logN(s)
N(s,a) to the value term and selects the node
with the highest value to expand. However, it’s established in Shah et al. (2020) that the MCTS with
appropriate polynomial rather than logarithmic bonus term in UCB provides an approximate value
function for a given state with enough simulations. This coincides with the empirically successful
AlphaGo (Silver et al., 2017) that also utilizes a polynomial form of UCB.
4 Algorithm
Starting from the initial states0, our algorithm evaluates the value ofs0 by executing N
simulations using MCTS with self-play, wherein the LLM functions both as an action pruner and a
proxy for the value function. This approach is detailed in Algorithm 1. The algorithm unfolds in two
primary stages: the rollout phase, where simulations are conducted to explore possible outcomes,
and the backward update phase, where the rewards gained are retroactively applied to update the
values of preceding nodes in the search tree.
Rollout. The rollout phase (line 3-13) in our algorithm combines theselection, expansion and
rollout steps that form the core of the traditional Monte Carlo Tree Search (MCTS) algorithm
introduced in Section 3.2. In this phase, we operate under the assumption that the action space has
been pruned by the LLM, resulting in a significantly reduced action seteA, compared to the original
action spaceA. During any given step up to the search depth limit, the max player maximizing the
outcome chooses the action that yields the highest UCB score. This score is calculated as the sum
of the empirical mean of accumulated rewards and a polynomial UCB bonus similar to that in Shah
7

## PDF Page 8

Algorithm 1LLM Self-Play with MCTS
Require: The number of MCTS simulationsN, the root nodes0, search depthH, the UCB bonus
function B : [H]×S×A→ R, the pruned action spaceeA :S→A , and the value function
proxy bV :S→ R,
1: Initialize N(s) = 0,evh(s) = 0,eqh(s,a ) = 0, for any(s,a )∈S×A and h∈{ 0, 1/2, 1,...,H }.
2: for simulationn← 1,...,N do
3: N(s0)←N(s0) + 1 /* Rollout */
4: for h← 0, 1,...,H − 1 do
5: ah← argmaxa∈ eA(sh)
eqh(sh,a)
N(sh◦a) +Bh(sh,a ) /* Max Player */
6: sh+1/2←sh◦ah
7: rh←R(sh,ah)
8: N(sh◦ah)←N(sh◦ah) + 1
9: bh← argminb∈ eA(sh◦ah)
eqh+1/2(sh◦ah,b))
N(sh◦ah◦b) −Bh+1/2(sh◦ah,b ) /* Min Player */
10: sh+1←sh◦ah◦bh
11: rh+1/2←R(sh◦ah,bh)
12: N(sh◦ah◦bh)←N(sh◦ah◦bh) + 1
13: end for
14: ev← bV (sH) /* Backward Update */
15: for h←H− 1,H− 2,..., 0 do
16: eqh+1/2(sh◦ah,bh)←rh+1/2 +evh+1(sh◦ah◦bh) /* Min Player */
17: ev←rh+1/2 +γev
18: evh+1/2(sh◦ah)←evh+1/2(sh◦ah) +ev
19: eqh(sh,ah)←rh +evh+1/2(sh◦ah) /* Max Player */
20: ev←rh +ev
21: evh(sh)←evh(sh) +ev
22: end for
23: end for
Ensure: eV (s0) = ev0(s0)
N
8

## PDF Page 9

et al. (2020) given by the following
Bh(s,a ) =βh· N(s)η1
N(s◦a)η2
, (4.1)
for any (h,s,a )∈H×S×A . Here, the functionN(·) :S→ N counts the number of times the
corresponding node is visited in our simulation,βh,η1,η2 are constant parameters, and we denote by
H ={0, 1/2, 1,··· ,H− 1/2} the set of all step and half-step leading up to the leaf nodes. The rollout
phase concludes once the simulation reaches the maximum depthH, at which point we proceed to
update the value estimates based on the outcomes of the simulation.
Backward update. We conduct backward update (line 14-22) starting from the leaf nodesH.
We use the input value functionbV as a proxy of the optimal valueV⋆ to estimateV⋆(sH). For any
step or half-steph∈H , we defineeqh(s,a ) as the sum of accumulated rewards received every time
after taking actiona at states, andevh(s) as the sum of accumulated rewards after visiting states.
We conduct the backward update following the minimax optimal bellman equation defined in(3.6)
and (3.5). The difference between the update for the min player and the max player is theγ factor,
which is only applied for the min player.
Finally, our algorithm outputs the average value collected at the root nodes0.
5 Theory
For the sake of theoretical analysis, we assume the full action spaceA and the pruned action space
eA are both independent of the state. For the simplicity of notation, we write[N] ={1, 2,...,N } for
anyN∈ N+.
The goal of our theory is to upper bound the suboptimality of our method, which is defined as
the gap between our value estimateeV and the optimal valueV⋆ defined in (3.4) such that
eV (s0)−V⋆(s0)
 =o(1), (5.1)
with the increasing number of simulation numberN. It’s noteworthy that deriving a policy from
the value estimate is straightforward. For any states, the actiona that maximizes (minimizes) the
value of the next stateeV (s◦a) is the optimal action for the max (min) player with respect to the
value functioneV. In order to prove the above statement, we make the following assumption about
the quality of the LLM-based value function proxy.
9

## PDF Page 10

Assumption 5.1(Quality of LLMs as critic). There existsε0> 0 such that
∥bV−V⋆∥∞≤ε0, (5.2)
Since our algorithm is built upon the pruned action space by LLMs, mirroring the definition of
V⋆ in (3.4), we define the optimal value under such pruned action space as
eV⋆(s) = max
a∈ eA
min
b∈ eA

E

r(s,a,b )

+γ·eV⋆(s◦a◦b)

, (5.3)
where r(s,a,b ) is the total reward of the max player and the min player after they both take an
action as defined in(3.2) and eA is the pruned action space. We decompose the suboptimality in
(5.1) with the help ofeV⋆ as follows,
eV (s0)−V⋆(s0)
 =
eV (s0)−eV⋆(s0)

| {z }
ϵ†: estimation error
+
eV⋆(s0)−V⋆(s0)

| {z }
ϵ‡: pruning error
. (5.4)
Here, the estimation error is the gap between the value estimated by our MCTS algorithm and
the true optimal value function under the same pruned action space. The pruning error is the
gap between optimal value function on the original action space and the pruned action space. To
characterize the estimation error, we give the following theorem.
Theorem 5.2(Estimation Error). Set η1 = 1/4 and η2 = 1/2 in Algorithm 1. For anys0∈S , there
exists constants{βh}h∈H such that
ϵ† =
eV (s0)−eV⋆(s0)
≤γHε0 +O
|eA|√
N

,
where γ is the discount factor,H is the search depth,N is the number of simulations in Algorithm
1, eA is the pruned action space,ε0 =∥bV−V⋆∥∞ is the estimation error of the value function proxy
defined in Assumption (5.1).
Proof. See Appendix A for a detailed proof.
The analysis of the estimation error follows a similar idea with the single-agent MCTS non-
asymptotic analysis (Shah et al., 2020). We show that, the backward update in Algorithm 1 of the
min player and the max player mirrors twice of value iteration, and thus is contractive. Then, we
use induction to prove
To quantify the pruning error and give an error bound of orderO(1/
√
N), we utilize the
10

## PDF Page 11

LogSumExp (LSE) operator defined as follows
LSE(f,X,τ ) = 1
τ· log
 1
|X|·
X
x∈X
exp

τ·f(x)

(5.5)
for any finite setX, functionf :X7→ R, andτ≥ 0. This function well approximates the maximum
item ofX, as stated in the following lemma.
Lemma 5.3. For any finite setX and τ >0, it holds that
LSE(f,X,τ )− max
x∈X
f(x)
≤ log|X|
τ ,
where the LogSumExp operatorLSE is defined in (5.5).
Proof. See Appendix B.1 for a detailed proof.
By Lemma 5.3, the LogSumExp operator coincides with themax operator whenτ→∞ . For
anyj∈{ 0, 1/2}, we defineQ⋆
j(s,a ) as
Q⋆
j(s,a ) = E

(−1)2j·R(s,a )

+ (−γ)2j·V⋆
j (s◦a),
where V⋆
0 and V⋆
1/2 are defined in (3.6) and (3.5), respectively.
Definition 5.4(Quality of LLMs as pruner). For anyτ≥ 0, we define
ε1(τ) = max
j∈{0,1/2}
max
s∈S
LSE

Q⋆
j(s,·),A,τ

− LSE

Q⋆
j(s,·), eA,τ
, (5.6)
whereA and eA denote the original and pruned action space, respectively.
Proposition 5.5. It holds for anyτ >0 and s∈S that
ϵ‡ =
V⋆(s)−eV⋆(s)
≤ 2
1−γ·

ε1(τ) + 2 log(|A||eA|)
τ

,
where ε1(τ) is defined in Definition 5.4.
Proof. See Appendix B.2 for a detailed proof.
Combining (5.4), Theorem 5.2 and Proposition 5.5 together, we have the following corollary.
11

## PDF Page 12

Corollary 5.6. Under the same settings in Theorem 5.2, it holds that
eV (s0)−V⋆(s0)
≤ eO

γHε0 + ε1(
√
N)
1−γ + |eA|√
N

,
where eO hides constant factors and logarithms terms and|eA| is the cardinality of the pruned action
space.
We denoteϵcritic =γHε0 and ϵpruner = ε1(
√
N)
1−γ . Corollary 5.6 reveals that the suboptimality of
the value estimation in our Algorithm 1 vanishes at a sublinear rate with respect to the number of
simulations N up to errors incurred from LLM as critic and action pruner. Thus, with a proper
chosen simulation number, our algorithm well approximates the optimal value function. Notice that
if the LLM does not prune the action space at all, the last error term in Corollary 5.6 becomes
eO

|A|√
N

, which is much bigger since|A|≫| eA|.
6 Experiments
Actor
<Prompt> As a chess AI, your task is to complete only the next move
of the following PGN:
PGN:
1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 b5 5. Bb3 Nf6 6.
<Response> d4
50
50
50
1. e4 e5 2. Nf3 Nc6
3. Bb5 a6 4. Ba4 b5
5. Bb3 Nf6
Actor
<Prompt> As a chess AI, your task is to complete only the next move
of the following PGN:
PGN:
1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 b5 5. Bb3 Nf6 6. 
<Response> O-O
...
d4 O-O
50
Critic
<Prompt> Please evaluate the strategic position of the
chess board for the white player, focusing on positional
advantage rather than the value of the pieces. Use
centipawns as the metric for your evaluation. Disregard
the material value and concentrate on positional aspects
such as piece coordination, pawn structure, and
attacking potential.
{1-shot example}
FEN: R1BQK1NR/PPP1PPPP/8/...
Analysis:
<Response> White's pieces are well-coordinated for
the opening phase ...
Estimated centipawn advantage for White: +50
50s0
a0
s1/2
a1/2
s1
...
sH-1/2
aH-1/2
sH
Backward
Update
Centipawn advantage of white
(Material value): 0
Figure 1: Algorithm illustration for chess. We assume black nodes corresponds to the state where
the black player has just made a move, and vice versa for the white nodes.
12

## PDF Page 13

We detail our experiments conducted across three different game scenarios. For each experiment,
we configure the LLM as an action pruner, allowing it to suggest what it deems as the optimal action
20 times for each state, with a temperature setting of 0.7. We setη1 =η2 = 1/2 and βh = 1.25 for
anyh∈H for the UCB bonus defined in(4.1). We begin by exploring two initial toy experiments:
chess puzzles and MiniGo, where the LLM’s role is solely to act as an action pruner. Given the
shorter game horizons in these scenarios, we directly use the game’s outcome as a proxy for the
value function. Specifically, outcomes of winning, losing, and drawing are assigned rewards of 1, -1,
and 0, respectively. Afterwards, we will present our main experiment conducted on full chess games,
where we set a finite search depth and use a hybrid of rule-based and LLM-based value function
proxy as illustrated in Figure 1.
6.1 Chess Puzzle
Our first experiment setting is chess checkmate puzzles. We collect chess puzzles from lichess1. The
puzzles have different themes describing the topic of the puzzle, such as winning the game with
style, or carrying out special moves. We pick the puzzles with themesmateInN. The corresponding
descriptions are shown in Table 1.
Theme Description
mateIn1 Deliver checkmate in one move.
mateIn2 Deliver checkmate in two moves.
mateIn3 Deliver checkmate in three moves.
mateIn4 Deliver checkmate in four moves.
mateIn5 Figure out a long (≥ 5) mating sequence.
Table 1: Themes
Since both the white player and the black player are possible to be the puzzle solver, we name
the role corresponding to the puzzle solver as theagent, and name the other one as theopponent.
We define the “depth” of a puzzle as the number of moves needed to deliver checkmate. We denote
the state corresponding to the starting point of the puzzle ass0. For a puzzle with depthH, we
would know if the agent has solved the puzzle or not at stepsH−1◦aH−1 =s0◦a0◦a1/2◦···◦ aH−1.
Without loss of generality, we assume the agent is the max player and the opponent is the min player.
And the agent gets a reward of 1 if he delivers checkmate within required steps, and -1 otherwise.
Since puzzles with depth 1 and 2 are quite simple, we only consider puzzles with depthd =
3, 4,..., 8. We construct the evaluation dataset corresponding to each depth by taking one hundred
1https://database.lichess.org/#puzzles
13

## PDF Page 14

Puzzle Depth Vanilla LLM MCTS ( 50) MCTS ( 10, 000) LLM + MCTS (50)
3 10% 1% 33% 74%
4 15% 1% 10% 67%
5 5% 0% 2% 19%
6 4% 0% 0% 24%
7 1% 0% 0% 37%
8 0% 0% 0% 43%
Table 2: Percentage of solved chess puzzles by different methods. The best performance is marked
with a bold font.
puzzles with the highest rating judged by lichess users. We implement our Algorithm 1 with
gpt-3.5-turbo-instruct for its lower cost. We compare our method with the following baseline
methods:
Vanilla LLM: The vanilla LLM method uses majority voting to pick action out of it’s proposed
candidates. We set the temperature to 0.7 and set the number of chat completion choices to 20. And
we use majority voting to pick the most popular legal answer from the 20 answers by the LLM. We
choose gpt-3.5-turbo-instruct to conduct our experiment to align with our proposed method.
MCTS (50) and MCTS (10,000): The vanilla MCTS method with 50 and 10,000 simulations. In
this chess puzzle setting, the only difference between this baseline and our proposed algorithm is the
number of simulations and the action space. The action space here is the full action space instead of
the pruned action space by LLM.
The results are as shown in Table 2. By combining LLM and MCTS self-play, our method
outperforms both LLM and MCTS baselines by a huge margin. Even with only50 simulations, our
method outperforms the MCTS baseline with10, 000 simulations.
6.2 MiniGo
We use5× 5 go board as another toy example. We adopt the ko rule which states that the stones
on the board must never repeat a previous position of stones. We test our method and the baseline
methods by letting them play as black with the initiative against a fixed opponent who adopts
vanilla MCTS methods with 1,000 simulations and plays as white. Since the game on a5× 5 go
board is still very short, we set the depth of the MCTS to a large number so that we directly use
the game’s outcome as a proxy for the value function. The outcomes of winning, losing, and drawing
are assigned rewards of 1, -1, and 0, respectively. Note that the first player always has an advantage
in Go. We use the territory score as our metric, which is defined by the territory of the black player
minus that of the white player. We repeat the battle for 20 times and report the average score.
14

## PDF Page 15

The results are shown in Table 3. Our algorithm achieves the highest advantage against the fixed
opponent.
LLM LLM + MCTS (50) MCTS ( 50) MCTS ( 10, 000)
-8.0 11.9 1.3 9.5
Table 3: The score of different methods playing MiniGo (5× 5) against a vanilla MCTS baseline
with 1,000 simulations.
6.3 Chess: Full Game
Our previous experiments on chess puzzles have shown the efficiency of LLM as MCTS pruner. In
this part, we evaluate our method against the stockfish engine2 in full games. In a full game scheme,
the game tree would become deep. Thus, we set a fixed MCTS search depth of10 and use a hybrid
value function proxy composed of both a rule based centipawn evaluator and a LLM-based critic.
Rule-based critic:The rule-based critic we use calculates the piece values of the current board in
centipawns. The centipawn is the unit of measure used in chess as measure of the advantage. The
value of a pawn is 100 by default. We assign a value for each of piece in Table 4. Our critic evaluates
the current board by subtracting the total value of the current player’s pieces by the total value of
the opponent’s pieces and divide the result by 1,000. For example, if the black player has one more
queen than the white player in the current board, the value evaluated by the critic for the black
player is 0.9. We denote this rule-based critic asVrule :S→ R. Specifically, if the game is finished,
we set this critic value as 10 for the winner or 0 if the game is a draw.
Piece Pawn Knight Bishop Rook Queen
Value 100 325 325 500 900
Table 4: Centipawn value for each kind of piece.
LLM-based critic:The LLM-based critic evaluates the strategic position of the chess board such
as piece coordination, pawn structure and attacking potential, focusing on positional advantage
rather than the value of the pieces. It also uses centipawn as the unit of metric and we divide the
result by 1,000 just like the rule-based critic. The prompt we use for LLM-based critic are shown in
Figure 1. We denote the LLM-based critic asVLLM :S→ R.
We combine the rule-based critic and the LLM-based critic by adding them together, i.e.
bV (s) =Vrule(s) +VLLM(s). In practice, we usegpt-4 with a temperature of 0 as the backend of the
2https://stockfishchess.org/
15

## PDF Page 16

LLM-based critic, and for consistency, we also usegpt-4 as the backend of the actor. To evaluate the
performance, we define a score function that maps “win”, “tie”, and “lose” to1, 1/2, and0, respectively.
We evaluate our method, the standalone LLMs and conventional MCTS by playing against Stockfish
engine with different engine levels. The results are shown in Table 5. For the MCTS baseline, we
run it in two way, one with a search depth of512 so that no critic is needed because the game is
simulated to the end, and the other one with a search depth of10 and is equipped with only the
rule-based criticVrule same with our proposed method. However, we find that both MCTS baseline
approaches failed to achieve a win or draw against the stockfish engine.
Level LLM + MCTS (50) LLM MCTS ( 100, 000)
1 0.78 0.35 0
2 0.73 0.15 0
3 0.47 0.05 0
Table 5: The score of different methods playing chess against different levels of stockfish engine.
7 Conclusion
In this study, we harness the unique capabilities of Large Language Models (LLMs) as black-box
oracles and Monte-Carlo Tree Search (MCTS) as planning oracles to develop a novel self-play
algorithm tailored for deterministic turn-based zero-sum games. Our approach positions the LLM to
fulfill dual roles: firstly, as an action pruner, narrowing the breadth of the MCTS search tree, and
secondly, as a value function proxy, thereby shortening the depth required for the MCTS search tree.
This dual functionality enhances the efficiency and effectiveness of both methodologies.
Our research is supported by both theoretical and empirical analyses. Theoretically, we demon-
strate that the suboptimality of the estimated value in our method is proportional toO(| eA|√
N ) up to
errors incurred by using LLM as critic and action pruner, whereN is the number of simulations and
eA is the pruned action space. Empirically, through tests in chess and Go, we showcase our method’s
ability to tackle complex problems beyond the reach of traditional MCTS, as well as to outperform
the direct application of LLMs, highlighting its potential to advance the field of game theory and
artificial intelligence.
16

## PDF Page 17

References
Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F. L., Almeida, D.,
Altenschmidt, J., Altman, S., Anadkat, S. et al.(2023). Gpt-4 technical report.arXiv preprint
arXiv:2303.08774.
Agrawal, R.(1995). Sample mean based index policies by o (log n) regret for the multi-armed bandit
problem. Advances in applied probability, 27 1054–1078.
Akata, E., Schulz, L., Coda-Forno, J., Oh, S. J., Bethge, M.and Schulz, E.(2023). Playing repeated
games with large language models.arXiv preprint arXiv:2305.16867.
Audibert, J.-Y., Munos, R. and Szepesvári, C. (2009). Exploration–exploitation tradeoff using
variance estimates in multi-armed bandits.Theoretical Computer Science, 410 1876–1902.
Auer, P., Cesa-Bianchi, N.and Fischer, P.(2002). Finite-time analysis of the multiarmed bandit
problem. Machine learning, 47 235–256.
Azuma, K.(1967). Weighted sums of certain dependent random variables.Tohoku Mathematical
Journal, Second Series, 19 357–367.
Baier, H.and Winands, M. H.(2012). Beam monte-carlo tree search. In2012 IEEE Conference on
Computational Intelligence and Games (CIG). IEEE.
Berglund, L., Tong, M., Kaufmann, M., Balesni, M., Stickland, A. C., Korbak, T. and Evans, O.
(2023). The reversal curse: Llms trained on" a is b" fail to learn" b is a". arXiv preprint
arXiv:2309.12288.
Bertsekas, D.(2012). Dynamic programming and optimal control: Volume I, vol. 4. Athena scientific.
Champandard, A. J.(2014). Monte-carlotreesearchintotalwar: Romeii’scampaignai. AIGameDev.
com: http://aigamedev. com/open/coverage/mcts-rome-ii, 4.
Churchill, D.and Buro, M.(2013). Portfolio greedy search and simulation for large-scale combat in
starcraft. In 2013 IEEE Conference on Computational Inteligence in Games (CIG). IEEE.
Coulom, R. (2006). Efficient selectivity and backup operators in monte-carlo tree search. In
International conference on computers and games. Springer.
Feng, X., Luo, Y., Wang, Z., Tang, H., Yang, M., Shao, K., Mguni, D., Du, Y.andWang, J.(2023a).
Chessgpt: Bridging policy learning and language modeling.arXiv preprint arXiv:2306.09200.
17

## PDF Page 18

Feng, X., Wan, Z., Wen, M., Wen, Y., Zhang, W.and Wang, J.(2023b). Alphazero-like tree-search
can guide large language model decoding and training.arXiv preprint arXiv:2309.17179.
Hao, S., Gu, Y., Ma, H., Hong, J. J., Wang, Z., Wang, D. Z.and Hu, Z.(2023). Reasoning with
language model is planning with world model.arXiv preprint arXiv:2305.14992.
Huang, J. and Chang, K. C.-C.(2022). Towards reasoning in large language models: A survey.
arXiv preprint arXiv:2212.10403.
Huang, L., Yu, W., Ma, W., Zhong, W., Feng, Z., Wang, H., Chen, Q., Peng, W., Feng, X., Qin, B.
et al.(2023). A survey on hallucination in large language models: Principles, taxonomy, challenges,
and open questions.arXiv preprint arXiv:2311.05232.
Justesen, N., Tillman, B., Togelius, J.and Risi, S.(2014). Script-and cluster-based uct for starcraft.
In 2014 IEEE conference on computational intelligence and games. IEEE.
Kishimoto, A.and Schaeffer, J.(2002). Transposition table driven work scheduling in distributed
game-tree search. InAdvances in Artificial Intelligence: 15th Conference of the Canadian Society
for Computational Studies of Intelligence, AI 2002 Calgary, Canada, May 27–29, 2002 Proceedings
15. Springer.
Kocsis, L.and Szepesvári, C.(2006). Bandit based monte-carlo planning. InEuropean conference
on machine learning. Springer.
Liu, Z., Hu, H., Zhang, S., Guo, H., Ke, S., Liu, B.and Wang, Z.(2023). Reason for future, act for
now: A principled framework for autonomous llm agents with provable sample efficiency.arXiv
preprint arXiv:2309.17382.
Lowerre, B.and Reddy, R.(1976). The harpy speech recognition system: performance with large
vocabularies. The Journal of the Acoustical Society of America, 60 S10–S11.
Mao, S., Cai, Y., Xia, Y., Wu, W., Wang, X., Wang, F., Ge, T. and Wei, F.(2023). Alympics:
Language agents meet game theory.arXiv preprint arXiv:2311.03220.
Pearl, J.(1980). Scout: A simple game-searching algorithm with proven optimal properties. In
AAAI.
Pepels, T.and Winands, M. H.(2012). Enhancements for monte-carlo tree search in ms pac-man.
In 2012 IEEE Conference on Computational Intelligence and Games (CIG). IEEE.
18

## PDF Page 19

Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J. and
Genewein, T. (2024). Grandmaster-level chess without search.arXiv preprint arXiv:2402.04494.
Schaeffer, J.(1989). The history heuristic and alpha-beta search enhancements in practice.IEEE
transactions on pattern analysis and machine intelligence, 11 1203–1212.
Sephton, N., Cowling, P. I., Powley, E.and Slaven, N. H.(2014). Heuristic move pruning in monte
carlo tree search for the strategic card game lords of war. In2014 IEEE conference on computational
intelligence and games. IEEE.
Shah, D., Xie, Q.and Xu, Z.(2020). Non-asymptotic analysis of monte carlo tree search. InAbstracts
of the 2020 SIGMETRICS/Performance Joint International Conference on Measurement and
Modeling of Computer Systems.
Shridhar, M., Yuan, X., Côté, M.-A., Bisk, Y., Trischler, A.and Hausknecht, M.(2020). Alfworld:
Aligning text and embodied environments for interactive learning.arXiv preprint arXiv:2010.03768.
Silver, D., Schrittwieser, J., Simonyan, K., Antonoglou, I., Huang, A., Guez, A., Hubert, T.,
Baker, L., Lai, M., Bolton, A. et al.(2017). Mastering the game of go without human knowledge.
nature, 550 354–359.
Soemers, D. J., Sironi, C. F., Schuster, T.and Winands, M. H.(2016). Enhancements for real-time
monte-carlo tree search in general video game playing. In2016 IEEE Conference on Computational
Intelligence and Games (CIG). IEEE.
Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y. and Narasimhan, K. (2023). Tree of
thoughts: Deliberate problem solving with large language models.arXiv preprint arXiv:2305.10601.
Zhang, Y., Li, Y., Cui, L., Cai, D., Liu, L., Fu, T., Huang, X., Zhao, E., Zhang, Y., Chen, Y. et al.
(2023). Siren’s song in the ai ocean: A survey on hallucination in large language models.arXiv
preprint arXiv:2309.01219.
Zhou, H., Gong, Y., Mugrai, L., Khalifa, A., Nealen, A.and Togelius, J.(2018). A hybrid search
agent in pommerman. InProceedings of the 13th international conference on the foundations of
digital games.
19

## PDF Page 20

A Value Estimation Error Analysis
Without loss of generality, we assume the root node correspond to the state where the max player is
about to make a move. Thus, the leaf nodes correspond to the state where the min player is about to
make a move. For anyh∈{ 0, 1/2,...,H − 1/2,H}, denote bynh the number of nodes at levelh and
denote bys(1)
h ,s (2)
h ,...,s (nh)
h ∈S the nodes in at levelh. We denoteK =|eA| the cardinality of the
pruned action space and represent the pruned action space by[K]. We rewrite the bonus function as
Bh(s,a ) =β
1/ξh
h · N(s)
αh/ξh
p
N(s◦a)
.
For any(s,a )∈S× [K], we denote by
eq⋆
H−1/2(s,a ) = E

R(s,a )

+γev⋆
H(s◦a)
the estimated expected return for the min player at levelH− 1/2 for taking actiona at states, where
ev⋆
H is the input value function of Algorithm 1 as an estimation of the true value functionV⋆. Since
the levelH− 1/2 corresponds to the min player, we define
ev⋆
H−1/2(s) = min
a∈[K]
eq⋆
H−1/2(s,a ).
Then, we define recursively
eq⋆
h(s,a ) = E

R(s,a )

+ev⋆
h+1/2(s◦a), ev⋆
h(s) = max
a∈[K]
eq⋆
h(s,a ) (A.1)
eq⋆
h+1/2(s,a ) = E

R(s,a )

+γev⋆
h+1(s◦a), ev⋆
h+1/2(s) = min
a∈[K]
eq⋆
h+1/2(s,a ) (A.2)
for anyh =H− 1,H− 2,..., 0. Meanwhile, we denote by
ea⋆
h(s)∈ argmax
a∈[K]
eq⋆
h(s,a ), ea⋆
h+1/2(s)∈ argmin
a∈[K]
eq⋆
h+1/2(s,a )
the optimal action at states according to the value functionq, and by
∆h(s) =evh(s)− max
a∈[K],a̸=a⋆
h(s)
eq⋆
h(s,a ), ∆h+1/2(s) =ev⋆
h+1/2(s)− max
a∈[K],a̸=a⋆
h+1/2(s)
eq⋆
h+1/2(s,a ) (A.3)
the gap between the optimal arm and the second optimal arm at states. Furthermore, we define
the empirical value functions of our Algorithm 1. For each levelh∈{ 0, 1/2, 1,...,H − 1/2}, denote
20

## PDF Page 21

byev(n)
h (s) the sum of discounted rewards collected at states during n∈ N+ visits of it.
A.1 Non-stationary Multi-Arm Bandit
Consider non-stationary multi-arm bandit (MAB) problems. Let there beK≥ 1 arms or actions and
let Xk,t denote the random reward obtained by playing the armk∈ [K] for thet-th time witht≥ 1.
We assume that the optimal arm is unique. We denote by¯Xk,n = 1
n
Pn
t=1Xk,t the empirical mean of
the reward obtained by playing armk for n times and denote byµk,n = E[ ¯Xk,n] the expectation of
the empirical mean. We assume that the optimal arm is unique. We make the following assumptions
about the rewardXk,t.
Assumption A.1. There exists an absolute constantR such thatXk,t∈ [−R,R ] for any arm
k∈ [K].
Assumption A.2. The reward sequence{Xk,t :t≥ 1} is a non-stationary process such that
1. there existsµk for anyk∈ [K] such that
µk = lim
n→∞
E
"
1
n
nX
t=1
Xk,t
#
.
2. there existsβ∈ (1,∞) and ξ∈ (0,∞) such that for anyz∈ [1,∞) and n∈ N+,
P
 nX
t=1
Xk,t−nµk≥√nz
!
≥ β
zξ, P
 nX
t=1
Xk,t−nµk≤−√nz
!
≥ β
zξ.
Assumption A.1 states that the reward is bounded for all arms. And Assumption A.2 establishes
the convergence and concentration properties of the process. Those assumptions holds naturally for
bounded and deterministic reward setting.
Consider the following variant of UCB algorithm applied to the above non-stationary MAB.
In Algorithm 2,Tk,t is the number of times armk has been played, up to (including) timet,
Uk,s,t is the upper confidence bound for armk when it is playeds times in total oft time steps, and
Bt,s is the bonus term, whereβ, ξ are constants defined in Assumption A.2 andα∈ (0,∞) is a
tuning parameter that controls the exploration and exploitation trade-off. A tie is broken arbitrarily
when selecting an arm in Line 4.
Denote byµmax = maxk∈[K]µk the optimal value with respect to the converged expectation, and
bykmax∈ argmaxk∈[K]µk the corresponding optimal arm. We assume the optimal arm is unique.
21

## PDF Page 22

Algorithm 2A variant of Upper Confidence Bound (UCB) algorithm (Max Player)
Require: A non-stationary MAB withK arms. Parametersα, β, ξ.
1: Initialize Tk,0← 0 for anyk∈ [K].
2: for t← 0, 1,... do
3: Uk,s,t←Ps
τ=1Xk,τ +Bt,s, whereBt,s = β1/ξ·tα/ξ
√s , for anys∈ [t]
4: kt← argmaxk∈[K]Uk,Tk,t−1,t−1 /* Pull arm kt and get reward Xkt,Tk,t−1+1. */
5: Tkt,t←Tkt,t−1 + 1
6: Tk,t←Tk,t−1,∀k∈ [K]\{kt}
7: end for
Denote by ∆max = mink∈[K],k̸=kmax|µmax−µk| the gap between the optimal arm and the second
optimal arm, and define
τ(t) =

(2/∆max·β
1/ξ)2·t
2α/ξ
. (A.4)
Also, we denote by
τ⋆ = min

t∈ N+ :t≥τ(t) and 2Rτ(t)≥
√
t + 2R(4K− 3)
	
(A.5)
Denote by ¯Xn = 1
n
P
k∈[K]
P
t∈[Tk,n]Xk,t the empirical mean reward under the Algorithm 2. The
following theorem establishes theoretical analysis for Algorithm 2.
Theorem A.3(Theorem 3, Shah et al. (2020)). Under Assumptions A.1 and A.2, the following
holds for Algorithm 2 with anyα∈ (2,∞)∩ [ξ/4,ξ/2).
1. Let ∆max = mink∈[K],k̸=kmax|µmax−µk|. It then holds that
E[ ¯Xn]−µmax
≤|µkmax,n−µmax| +
2R(K− 1)·

2/∆max·β
1/ξ
2·n
2α/ξ + 2
α−2 + 1

n . (A.6)
2. It holds for anyn∈ N+ and z∈ [1,∞) that
P

n ¯Xn−nµmax≥n
2α/ξz

≤ β′
zα−1, P

n ¯Xn−nµmax≤−n
2α/ξz

≤ β′
zα−1, (A.7)
where
β′ = max
(
2R(τ⋆− 1)1−2α/ξ, 2

2RK(2/∆max)
1/ξα−1· max

β, 2(K− 1)
(α− 1)(1 +τ(τ⋆))α−1
)
.
Here, ∆max is the gap between the optimal arm and the second optimal arm,τ and τ⋆ are given
22

## PDF Page 23

by (A.4) and (A.5), respectively. Theorem A.3 provides both the convergence guarantee (A.6) and
the concentration guarantee (A.7) of the UCB algorithm described in Algorithm 2.
Min player counterpart. We can construct a min player version of the non-stationary multi-arm
bandit by adopting a negative bonus and choosing the arm with lowest UCB value. We include the
algorithm here for completeness.
Algorithm 3A variant of Upper Confidence Bound (UCB) algorithm (Min Player)
Require: A non-stationary MAB withK arms. Parametersα, β, ξ.
1: Initialize Tk,0← 0 for anyk∈ [K].
2: for t← 0, 1,... do
3: Uk,s,t←Ps
τ=1Xk,τ−Bt,s, whereBt,s = β1/ξ·tα/ξ
√s , for anys∈ [t]
4: kt← argmink∈[K]Uk,Tk,t−1,t−1 /* Pull arm kt and get reward Xkt,Tk,t−1+1. */
5: Tkt,t←Tkt,t−1 + 1
6: Tk,t←Tk,t−1,∀k∈ [K]\{kt}
7: end for
Similarly, wedefineµmin = mink∈[K]µk,kmin = argmink∈[K]µk, and∆min = mink∈[K],k̸=kmin|µmin−
µk|. Then, we mirror Theorem A.3 to give the following analysis for the min player.
Corollary A.4 (UCB Min Player). Under Assumptions A.1 and A.2, the following holds for
Algorithm 3 with anyα∈ (2,∞)∩ [ξ/4,ξ/2).
1. Let ∆min = mink∈[K],k̸=kmin|µmin−µk|. It then holds that
E[ ¯Xn]−µmin
≤|µkmin,n−µmin| +
2R(K− 1)·

2/∆min·β
1/ξ
2·n
2α/ξ + 2
α−2 + 1

n . (A.8)
2. There exist constantβ′∈ (1,∞) depending onR,K, ∆min,β, ξ and α such that it holds for
anyn∈ N+ and z∈ [1,∞) that
P

n ¯Xn−nµmin≥n
2α/ξz

≤ β′
zα−1, P

n ¯Xn−nµmin≤−n
2α/ξz

≤ β′
zα−1. (A.9)
A.2 Leaf Level
The leaf nodes at levelH are children of nodes at levelH− 1/2 in the MCTS tree. Without loss of
generality, we assume the leaf nodes correspond to the state where the max player is about to make a
move, the same as the root nodes0. Therefore, the nodes at levelH−1/2 correspond to the min player.
Consider nodei∈ [nH−1/2] at levelH− 1/2, corresponding to statesi. Each time the min player is at
23

## PDF Page 24

this node, it takes an actionaH−1/2∈ [K] and reaches the nodes′
H =s(i)
H−1/2◦aH−1/2 at the leaf level
H. Then, the reward collected for the nodes(i)
H−1/2 and actionaH−1/2 isR(s(i)
H−1/2◦aH−1/2)+γev⋆
H(s′
H),
whereev⋆
H(s′
H) is calculated by the input value function proxy for Algorithm 1. Thus, each time the
node s(i)
H−1/2 is visited, the reward is the summation of bounded independent and identical (for a
given action) random variables and a deterministic evaluation. By Lemma C.2, there existsβH such
that the collected rewards ats(i)
H−1/2 satisfy the concentration property(C.1) and the convergence
property (C.2). This process mirrors the MAB problem we introduced in Section A.1. In order to
apply Theorem A.3 or Corollary A.4, we denote byRmax
h the maximum magnitude of the rewards
collected by all the nodes in levelh∈{ 0, 1/2, 1,...,H } and we quantify it later in Lemma C.3. Then,
we have the following lemma that establishes the convergence and concentration property of the
nodes in levelH− 1/2.
Lemma A.5 (Leaf). Consider a node corresponding to states(i)
H−1/2 at levelH− 1/2 within the
MCTS fori∈ [nH−1/2]. Letev(n)
H−1/2(s(i)
H−1/2) be the total discounted reward collected ats(i)
H−1/2 during
n∈ N+ visits of it, to one of itsK leaf nodes under the UCB policy. Then, there exists appropriately
large βH−1/2∈ (0,∞) such that the following holds for a givenξH−1/2> 0 and αH−1/2> 2.
1. It holds that
E
h
ev(n)
H−1/2(s(i)
H−1/2)
i
−n·ev⋆
H−1/2(s(i)
H−1/2)

≤ 2Rmax
H−1/2(K− 1)·
  2β
1/ξH−1/2
H−1/2
∆H−1/2(s(i)
H−1/2)
2
·n
2αH−1/2
ξH−1/2 + 2
αH−1/2− 2 + 1
!
.
2. There existβ′∈ (1,∞) such that it holds for anyn∈ N+ and z∈ [1,∞) that
P

ev(n)
H−1/2(s(i)
H−1/2)−n·ev⋆
H−1/2(s(i)
H−1/2)≥n
2αH−1/2
ξH−1/2 z

≤ β′
zαH−1/2−1,
P

ev(n)
H−1/2(s(i)
H−1/2)−n·ev⋆
H−1/2(s(i)
H−1/2)≤−n
2αH−1/2
ξH−1/2 z

≤ β′
zαH−1/2−1.
Proof. The proof follows directly from Corollary A.4.
A.3 Recursion
Lemma A.5 suggests that the convergence assumption(A.6) and concentration assumption(A.7) of
Theorem A.3 are satisfied byev(n)
H−1/2 for each node at levelH− 1/2 with αH−1/2 and ξ(H−1/2) defined
in Theorem 5.2 and with appropriately defined large enough constantβH−1/2. We claim that result
24

## PDF Page 25

similar to Lemma A.5, but for node at levelH−1, continues to hold with parametersαH−1 andξH−1
as defined in Theorem 5.2 and with appropriately defined large enough constantβH−1. And similar
argument will continue to apply going from levelh to h− 1/2 for allh∈{ 1/2, 1,...,H − 1,H− 1/2}.
That is, we shall assume that the convergence and concentration assumptions of Theorem A.3 or
Corollary A.4 hold forevh(·), for all nodes at levelh with parametersα(h) andξ(h) defined in Theorem
5.2 and with appropriately defined large enough constantβh, and then argue that such holds for
nodes at levelh− 1/2 as well. Thus, we can prove the results for allh∈{ 1/2, 1,...,H − 1,H− 1/2}
by induction.
To that end, we first consider the nodes corresponding to the max player. For anyh∈ [H− 1],
consider a node corresponding to states(i)
h at levelh within the MCTS fori∈ [nh]. As part of
the algorithm, whenever this node is visited, one of theK feasible actiona is taken and the node
sh+1/2 =s(i)
h ◦a at levelh + 1/2 will be reached. This results in a rewardR(s(i)
h ,a ) +evh(sh+1/2) at
node s(i)
h at levelh. SinceR(s,a ) is an independent, bounded valued random variable whileevh(·)
is effectively collected by following a path all the way to the leaf level. Inductively, we assume
thatevh+1/2(·) satisfies the convergence and concentration property for each node at levelh + 1/2,
with αh+1/2 and ξh+1/2 given by Theorem 5.2 and with appropriately defined large enough constant
βh+1/2. Therefore, by an application of Lemma C.2, it follows that this combined reward continues
to satisfy the convergence(A.6) and concentration(A.7) properties. Thus, we invoke Theorem A.3
and conclude the follow lemma.
Lemma A.6(Max player). Consider a node corresponding to states(i)
h at levelh in the MCTS
tree fori∈ [nh]. Letev(n)
h (s(i)
h ) be the sum discounted reward collected ats(i)
h during n∈ N+ visits.
Then, the following holds for the choice of appropriately largeβh+1/2> 0, for a givenξh+1/2> 0 and
αh+1/2> 2.
1. It holds that

1
n E
h
v(n)
h (s(i)
h )
i
−ev⋆
h(s(i)
h )
≤
2Rmax
h (K− 1)·
 2β
1/ξh
h
∆h(s(i)
h )
2
·n
2αh
ξh + 2
αh−2 + 1

n .
2. There exist a large enough constantβ′ ∈ (1,∞) such that it holds for anyn∈ N+ and
z∈ [1,∞) that
P

v(n)
h (s(i)
h )−n·ev⋆
h(s(i)
h )≥n
2αh
ξh z

≤ β′
zαh−1,
P

v(n)
h (s(i)
h )−n·ev⋆
h(s(i)
h )≤−n
2αh
ξh z

≤ β′
zαh−1.
25

## PDF Page 26

Next, we consider a node corresponding to states(i)
h−1/2 where the min player is about to make
a move for anyh∈ [H− 1]. Similarly, whenever this node is visited, one of theK feasible action
a is taken and the nodesh = s(i)
h−1/2◦a at level h will be reached. This results in a reward
R(s(i)
h−1/2,a ) +γevh−1/2(sh) at nodes(i)
h−1/2 at levelh− 1/2. Here, the only difference is theγ factor,
which does not effect our conclusion. By invoking Theorem A.3, we conclude the follow lemma.
Lemma A.7(Min player). Consider a node corresponding to states(i)
h−1/2 at levelh− 1/2 in the
MCTS tree fori∈ [nh−1/2]. Let ev(n)
h−1/2(s(i)
h−1/2) be the sum discounted reward collected ats(i)
h−1/2
during n∈ N+ visits. Then, the following holds for the choice of appropriately largeβh> 0, for a
givenξh> 0 and αh> 2.
1. It holds that

1
n E
h
ev(n)
h−1/2(s(i)
h−1/2)
i
−ev⋆
h−1/2(s(i)
h−1/2)
≤
2Rmax
h−1/2(K− 1)·
 2β
1/ξh−1/2
h−1/2
∆h−1/2(s(i)
h−1/2)
2
·n
2αh−1/2
ξh−1/2 + 2
αh−1/2−2 + 1

n .
2. There exist a large enough constantβ′ ∈ (1,∞) such that it holds for anyn∈ N+ and
z∈ [1,∞) that
P

ev(n)
h−1/2(s(i)
h−1/2)−n·ev⋆
h−1/2(s(i)
h−1/2)≥n
2αh−1/2
ξh−1/2 z

≤ β′
zαh−1/2−1,
P

ev(n)
h−1/2(s(i)
h−1/2)−n·ev⋆
h−1/2(s(i)
h−1/2)≤−n
2αh−1/2
ξh−1/2 z

≤ β′
zαh−1/2−1.
A.4 Error Analysis for Value Function Iteration
We now move to the second part of the proof. The value function iteration improves the estimation
of optimal value function by iterating Bellman equation. In effect, the MCTS tree is “unrolling”2H
steps of such an iteration. Specifically, letV (·) denote the value function before an iteration, and let
V′(·) be the value function after iteration. By definition, it holds for anys∈S ,
V′(s) = max
a∈[K]

E

R(s,a )

+V (s◦a)

. (A.10)
Recall that value iteration is contractive with respect to∥·∥ ∞ norm (Bertsekas, 2012). That is, for
anyh≥ 0,
∥V′−V⋆∥∞≤γ·∥V−V⋆∥∞. (A.11)
26

## PDF Page 27

Since we can flipping the sign ofR(·), V (·) and V′(·) without breaking the contractive nature, the
following iteration is also contractive with respect to∥·∥∞ norm,
V′(s) = min
a∈[K]

E

R(s,a )

+γV (s◦a)

. (A.12)
Thus, (A.11) still applies to the iteration corresponding to(A.12). By drawing connection between
(A.1) and (A.10) as well as (A.2) and (A.12), we conclude the following lemma.
Lemma A.8. The mean rewardev⋆
0(s0) collected under the MCTS policy at root notes0, starting
with input value function proxyV is such that
ev⋆
0(s0)−V⋆(s0)
≤γH∥V−V⋆∥∞. (A.13)
A.5 Completing Proof of Theorem 5.2
In summary, using Lemma A.5 and A.6, we conclude that the recursive relationship going from level
h− 1/2 to h− 1 and from levelh to h− 1/2 holds for allh∈ [H] with level 0 being the root. We set
αh =
αh+1/2
4 and ξh =αh+1/2. At roots(0), the query state that is input to the MCTS policy, we
have that aftern total simulations of MCTS, the empirical average of the rewards over thesen trial,
1
nv(n)
0 (s0) is such that using the fact that

1
n E

v(n)
0 (s0)

−ev⋆
0(s0)
 =O

n
2α0/ξ0−1
=O(1/√n), (A.14)
where the last equality follows fromα0 =ξ0/4. By Lemma A.8, it holds that
ev0(s0)−V⋆(s0)
≤γHε0, (A.15)
since ε0 =∥bV−V⋆∥∞. Combining (A.14) and (A.15), it then holds that

1
n E

v(n)
0 (s0)

−V⋆(s0)
≤γHε0 +O(1/√n). (A.16)
This concludes the proof of Theorem 5.2.
27

## PDF Page 28

B Pruning Analysis
B.1 Proof of the property of LSE
Proof of Lemma 5.3.Denote byx⋆ = argmaxx∈Xf(x). For anyτ≥ 0, we have
LSE(f,X,τ )− max
x∈X
f(x)
= 1
τ· log
 1
|X|·
X
x∈X
exp(τ·f(x))

−f(x⋆)
≥ 1
τ· log
 1
|X|· exp(τ·f(x⋆))

−f(x⋆)
=− log|X|
τ , (B.1)
where the first equality uses the definition ofx⋆ and the first inequality uses the fact thatexp(τ·
f(x))≥ 0 for anyx∈X and τ≥ 0.
Note that
max
x∈X
f(x)− LSE(f,X,τ ) (B.2)
= 1
τ· log
 1
|X|·
X
x∈X
exp(τ·f(x))

−f(x⋆)
≤ 1
τ· log

exp(τ·f(x⋆))

−f(x⋆)
= 0 (B.3)
where we use the definition ofx⋆ and the fact thatτ≥ 0.
Hence, we combine (B.1) and (B.3) to have
| LSE(f,X,τ )− max
x∈X
f(x)|≤ log|X|
τ , (B.4)
for anyτ≥ 0. Thus, we finish the proof of Lemma 5.3.
B.2 Proof of the pruning error bound
Proof of Proposition 5.5.By the notion of half-horizon, we mirror (3.5) to define
eV⋆
1/2(s) = min
a∈ eA

E

R(s,a )

+γ·eV⋆(s◦a)

. (B.5)
28

## PDF Page 29

Combining (5.3), (B.5), and the fact thatr(s,a,b ) =R(s,a ) +R(s◦a,b ), we have
eV⋆(s) = max
a∈ eA

E

R(s,a )

+eV⋆
1/2(s◦a)

. (B.6)
For the notational simplicity, we definebϵ(τ) as
bϵ(τ) = max
j∈{0,1/2}
max
s∈S


max
a∈A
− max
a∈ eA

Q⋆
j(s,a )
, (B.7)
where we defineV⋆
0 asV⋆, maxx∈X1f(x)−maxx∈X2f(x)as (maxx∈X1− maxx∈X2)(f(x)), andQ⋆
j(s,a )
as
Q⋆
j(s,a ) = E

(−1)2j·R(s,a )

+ (−γ)2j·V⋆
j (s◦a) (B.8)
for anyj∈{ 0, 1/2}.
By the definition ofbϵ(τ) in (B.7), we use triangle inequality to have
bϵ(τ)≤ max
j∈{0,1/2}
max
s∈S
max
a∈A
Q⋆
j(s,a )− LSE(Q⋆
j(s,·),A,τ )

+ max
j∈{0,1/2}
max
s∈S
LSE(Q⋆
j(s,·),A,τ )− LSE(Q⋆
j(s,·), eA,τ )

+ max
j∈{0,1/2}
max
s∈S
max
a∈ eA
Q⋆
j(s,a )− LSE(Q⋆
j(s,·), eA,τ )
. (B.9)
Invoking Lemma 5.3, we have
max
j∈{0,1/2}
max
s∈S
max
a∈A
Q⋆
j(s,a )− LSE(Q⋆
j(s,·),A,τ )
 + max
j∈{0,1/2}
max
s∈S
max
a∈ eA
Q⋆
j(s,a )− LSE(Q⋆
j(s,·), eA,τ )

≤ 2log(|A||eA|)
τ . (B.10)
for anyτ≥ 0. Plugging (B.9) and (B.10) into (B.7), we boundbϵ(τ) as follows,
bϵ(τ)≤ 2 log(|A||eA|)
τ + max
j∈{0,1/2}
max
s∈S
LSE(Q⋆
j(s,·),A,τ )− LSE(Q⋆
j(s,·), eA,τ )

≤ 2 log(|A||eA|)
τ +ϵ(τ) (B.11)
29

## PDF Page 30

for anyτ≥ 0. Here, the inequality uses the definition ofϵ(τ) in Definition 5.4. By (3.6), we have
|V⋆(s)−eV⋆(s)| =
max
a∈A

E

R(s,a )

+V⋆
1/2(s◦a)

− max
a∈ eA

E

R(s,a )

+eV⋆
1/2(s◦a)

≤
max
a∈ eA

E

R(s,a )

+V⋆
1/2(s◦a)

− max
a∈ eA

E

R(s,a )

+eV⋆
1/2(s◦a)
 +bϵ(τ)
≤ max
a∈ eA
E

R(s,a )

+V⋆
1/2(s◦a)− E

R(s,a )

−eV⋆
1/2(s◦a)
 +bϵ(τ)
≤ max
s∈S
V⋆
1/2(s)−eV⋆
1/2(s)
 +bϵ(τ), (B.12)
for anyτ≥ 0 and s∈S . Here, the first inequality uses the definition ofbϵ(τ) in Definition 5.4 and
the triangle inequality, the second inequality uses the contraction property ofmax operator, and the
last inequality uses the fact thats◦a∈S . Take the maximum fors∈S on the left-hand side of
(B.12), we obtain
max
s∈S
|V⋆(s)−eV⋆(s)|≤ max
s∈S
V⋆
1/2(s)−eV⋆
1/2(s)
 +bϵ(τ), (B.13)
for anyτ≥ 0. Emulating the similar proof, we have
|V⋆
1/2(s)−eV⋆
1/2(s)| =
min
a∈A

E

R(s,a )

+γ·V⋆(s◦a)

− min
a∈ eA

E

R(s,a )

+γ·eV⋆(s◦a)

=
max
a∈ eA

E

−R(s,a )

−γ·V⋆(s◦a)

− max
a∈ eA

E

−R(s,a )

−γ·eV⋆(s◦a)

≤
max
a∈ eA

E

−R(s,a )

−γ·V⋆(s◦a)

− max
a∈ eA

E

−R(s,a )

−γ·eV⋆(s◦a)
 +bϵ(τ)
≤ max
a∈ eA
E

−R(s,a )

−γ·V⋆(s◦a) + E

R(s,a )

+γ·eV⋆(s◦a)
 +bϵ(τ)
≤γ· max
s∈S
V⋆(s)−eV⋆(s)
 +bϵ(τ), (B.14)
for anyτ≥ 0 and s∈S . Here, the first inequality uses the definition ofbϵ(τ) in Definition 5.4 and
the triangle inequality, the second inequality uses the contraction property ofmax operator, and the
last inequality uses the fact thats◦a∈S . Take the maximum fors∈S on the left-hand side of
(B.14), we obtain
max
s∈S
|V⋆
1/2(s)−eV⋆
1/2(s)|≤ γ· max
s∈S
V⋆
1/2(s)−eV⋆
1/2(s)
 +bϵ(τ), (B.15)
30

## PDF Page 31

for anyτ≥ 0. Combining (B.13) and (B.15), we have that
max
s∈S
|V⋆(s)−eV⋆(s)|≤ 2
1−γ·bϵ(τ)
≤ 2
1−γ·

ϵ(τ) + 2 log(|A||eA|)
τ

,
for anyτ≥ 0. Here, the last inequality uses(B.11). Thus, we finish the proof of Proposition 5.5.
C Auxiliary Lemmas
Lemma C.1(The Azuma-Hoeffding’s Inequality (Azuma, 1967)). Let X1,...,X n be independent
random variables such thatXi∈ [ai,bi] almost surely. It then holds for anyt> 0 that
P
 nX
i=1
Xi− E
 nX
i=1
Xi

≥t
!
≤ exp
 
− 2t2
Pn
i=1(bi−ai)2
!
,
P
 nX
i=1
Xi− E
 nX
i=1
Xi

≤−t
!
≤ exp
 
− 2t2
Pn
i=1(bi−ai)2
!
,
Lemma C.2. Consider random variablesXi,Yi∈ R for i∈ N+ such thatXi’s are independent and
identically distributed taking values in[−B,B ] for someB >0 and Xi’s are independent ofYi’s.
Suppose there existsµY∈ R such that it holds for anyn∈ N+ that
lim
n→∞
E
"
1
n
nX
i=1
Yi
#
=µY,
and it holds for anyn∈ N+ and z∈ [1,∞) that
P
 nX
i=1
Yi−nµY≥nηz
!
≤ β
zξ, P
 nX
i=1
Yi−nµY≤−nηz
!
≤ β
zξ,
where β∈ (1,∞),ξ∈ (0,∞),η∈ [1/2, 1) are constants. LetZi =Xi +ρYi for someρ> 0, and let
µX = E[X1] be the expectation of allXi’s. Then, it holds for anyn∈ N+ that
lim
n→∞
E
"
1
n
nX
i=1
Zi
#
=µX +ρµY. (C.1)
31

## PDF Page 32

And it holds for anyn∈ N+ and z∈ [1,∞) that
P
 nX
i=1
Zi−n(µX +ρµY )≥nηz
!
≤ β′
zξ, P
 nX
i=1
Zi−n(µX +ρµY )≤−nηz
!
≤ β′
zξ, (C.2)
where β′ = (4ξB2/e)
ξ/2 + (2ρ)ξβ.
Proof. Following from Lemma C.1 and the fact thatXi’s are i.i.d. bounded random variables taking
value in[−B,B ], it holds for anyt≥ 0 that
P
 nX
i=1
Xi−nµX≥nt
!
≤ exp
 
− t2n
2B2
!
,
P
 nX
i=1
Xi−nµX≤−nt
!
≤ exp
 
− t2n
2B2
!
.
Thus, it holds for a large enough constantβ′ that
P
 nX
i=1
Zi−n(µX +ρµY )≥nηz
!
≤ P
 nX
i=1
Xi−nµX≥ nηz
2
!
+ P
 nX
i=1
Yi−nµY≥ nηz
2ρ
!
≤ exp

−z2n2η−1
8B2

+
2ρ
z
ξ
β.
To choose a proper value valueβ′, note that
zξ exp

−z2n2η−1
8B2

≤zξ exp

− z2
8B2

≤ (4ξB2)
ξ/2 exp(−ξ/2),
where the first inequality follows from the fact thatn∈ [1,∞) and η∈ [1/2, 1), and the second
inequality is obtained via treating the right-hand side as a function ofz and finding the maximum
of that function. Then, we conclude the proof of the first equation in (C.2) by setting
β′ = (4ξB2/e)
ξ/2 + (2ρ)ξβ.
We can prove the second equation by the same reasoning.
Lemma C.3(Maximum magnitude). Denote byRmax
h the maximum magnitude of the rewards
32

## PDF Page 33

collected by all the nodes in levelh∈{ 0, 1/2, 1,...,H }. It then holds for anyh∈ [H− 1] that
Rmax
H−1/2 =Rmax +γ(V max +ϵ0) (C.3)
Rmax
h =Rmax +Rmax
h+1/2 (C.4)
Rmax
h−1/2 =Rmax +γRmax
h . (C.5)
Proof. Since all the rewards are bounded byRmax. Then it follows from the definition ofV⋆ and
V⋆
1/2 in (3.5) and (3.6) that
V⋆(·)≤ 2Rmax +γ·

2Rmax +γ· (2Rmax +··· )

= 2Rmax·
 ∞X
i=0
γi
!
≤ 2Rmax
1−γ =V max,
V⋆
1/2(·)≤Rmax +γ·

2Rmax +γ· (2Rmax +··· )

≤ 2Rmax·
 ∞X
i=0
γi
!
≤ 2Rmax
1−γ =V max.
The rewards collected for the nodes and actiona at levelH− 1/2 is R(s,a ) +γev⋆
H(s◦a). Since the
ev⋆
H is provided by the input value function proxyV of Algorithm 2 and∥V−V⋆∥≤ ϵ0, it holds that
R(s,a ) +γev⋆
H(s◦a)
≤|R(s,a )| +γ·

|V max(s◦a)| +|ev⋆
H(s◦a)−V max(s◦a)|+

≤Rmax +γ(V max +ϵ0).
For anyh∈ [H− 1], the rewards collected for the nodes and actiona at levelh is
R(s,a ) +ev⋆
h+1/2(s◦a)
≤
R(s,a )
 +
ev⋆
h+1/2(s◦a)
≤Rmax +Rmax
h+1/2,
and for levelh− 1/2,
R(s,a ) +γevh(s◦a)
≤
R(s,a )
 +γ
evh(s◦a)
≤Rmax +γRmax
h ,
which concludes the proof of Lemma C.3.
33
