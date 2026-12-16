"""Game IR 常量与棋种元数据。"""
from __future__ import annotations

SCHEMA_VERSION = "game-ir-1.0"

HIDDEN_MODES = frozenset({"jieqi", "anqi", "zhencha"})

GAME_META = {
    "xiangqi": {"game_type": "xiangqi", "rule_set": "standard", "board_size": (9, 10), "codec": "iccs"},
    "jieqi": {"game_type": "xiangqi", "rule_set": "hidden_public_v1", "board_size": (9, 10), "codec": "iccs"},
    "anqi": {"game_type": "xiangqi", "rule_set": "hidden_public_v1", "board_size": (8, 4), "codec": "hidden_action"},
    "zhencha": {"game_type": "xiangqi", "rule_set": "hidden_public_v1", "board_size": (9, 10), "codec": "hidden_action"},
    "manchu": {"game_type": "xiangqi", "rule_set": "manchu", "board_size": (9, 10), "codec": "iccs"},
    "bawang": {"game_type": "xiangqi", "rule_set": "bawang", "board_size": (9, 10), "codec": "iccs"},
    "wuhu": {"game_type": "xiangqi", "rule_set": "wuhu", "board_size": (9, 10), "codec": "iccs"},
    "chess": {"game_type": "chess", "rule_set": "standard", "board_size": (8, 8), "codec": "uci"},
    "go9": {"game_type": "go", "rule_set": "chinese_counting", "board_size": (9, 9), "codec": "go_point"},
    "go13": {"game_type": "go", "rule_set": "chinese_counting", "board_size": (13, 13), "codec": "go_point"},
    "go19": {"game_type": "go", "rule_set": "chinese_counting", "board_size": (19, 19), "codec": "go_point"},
    "gomoku15": {"game_type": "gomoku", "rule_set": "free_gomoku", "board_size": (15, 15), "codec": "grid_point"},
    "gomoku19": {"game_type": "gomoku", "rule_set": "free_gomoku", "board_size": (19, 19), "codec": "grid_point"},
    # 五子棋标准规则（黑方禁手）；默认 free_gomoku 行为保持不变。
    "gomoku15_standard": {"game_type": "gomoku", "rule_set": "standard", "board_size": (15, 15), "codec": "grid_point"},
    "gomoku19_standard": {"game_type": "gomoku", "rule_set": "standard", "board_size": (19, 19), "codec": "grid_point"},
}

PLAY_MODES = tuple(GAME_META.keys())

# 棋语模型当前只训、只服务这四类标准棋（围棋/五子按路数分子模式）。
STANDARD_LLM_GAMES = ("xiangqi", "chess", "go", "gomoku")
STANDARD_LLM_MODES = (
    "xiangqi",
    "chess",
    "go9",
    "go13",
    "go19",
    "gomoku15",
    "gomoku19",
)

SIDE_NAMES = {
    "xiangqi": {"w": "红方", "b": "黑方"},
    "jieqi": {"w": "红方", "b": "黑方"},
    "anqi": {"w": "红方", "b": "黑方"},
    "zhencha": {"w": "红方", "b": "黑方"},
    "manchu": {"w": "红方", "b": "黑方"},
    "bawang": {"w": "红方", "b": "黑方"},
    "wuhu": {"w": "红方", "b": "黑方"},
    "chess": {"w": "白方", "b": "黑方"},
    "go9": {"w": "白", "b": "黑"},
    "go13": {"w": "白", "b": "黑"},
    "go19": {"w": "白", "b": "黑"},
    "gomoku15": {"w": "白", "b": "黑"},
    "gomoku19": {"w": "白", "b": "黑"},
    "gomoku15_standard": {"w": "白", "b": "黑"},
    "gomoku19_standard": {"w": "白", "b": "黑"},
}

GAME_TITLES = {
    "xiangqi": "中国象棋",
    "jieqi": "揭棋",
    "anqi": "暗棋",
    "zhencha": "侦查象棋",
    "manchu": "满洲棋",
    "bawang": "霸王棋",
    "wuhu": "五虎棋",
    "chess": "国际象棋",
    "go9": "9路围棋",
    "go13": "13路围棋",
    "go19": "19路围棋",
    "gomoku15": "15路五子棋",
    "gomoku19": "19路五子棋",
    "gomoku15_standard": "15路五子棋（标准规则）",
    "gomoku19_standard": "19路五子棋（标准规则）",
}
