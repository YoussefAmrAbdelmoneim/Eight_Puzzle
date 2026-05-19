import tkinter as tk
from tkinter import ttk
import time
import heapq
import copy
from collections import deque
import random
import math


class PuzzleState:
    def __init__(self, board, parent=None, move=None, depth=0, cost=0):
        self.board = board
        self.parent = parent
        self.move = move
        self.depth = depth
        self.cost = cost
        self.blank_pos = self.find_blank()

    def find_blank(self):
        for i in range(3):
            for j in range(3):
                if self.board[i][j] == 0:
                    return (i, j)
        return None

    def __eq__(self, other):
        return self.board == other.board

    def __hash__(self):
        return hash(tuple(tuple(row) for row in self.board))

    def __lt__(self, other):
        return self.cost < other.cost

    def is_goal(self):
        return self.board == [[1, 2, 3], [4, 5, 6], [7, 8, 0]]

    def get_possible_moves(self):
        moves = []
        i, j = self.blank_pos
        directions = [("UP", i - 1, j), ("DOWN", i + 1, j), ("LEFT", i, j - 1), ("RIGHT", i, j + 1)]
        for direction, ni, nj in directions:
            if 0 <= ni < 3 and 0 <= nj < 3:
                new_board = [row[:] for row in self.board]
                new_board[i][j], new_board[ni][nj] = new_board[ni][nj], new_board[i][j]
                moves.append((direction, new_board, (ni, nj)))
        return moves

    def display(self):
        result = ""
        for row in self.board:
            result += " ".join(str(x) if x != 0 else "·" for x in row) + "\n"
        return result

    def is_solvable(self):
        flat = [self.board[i][j] for i in range(3) for j in range(3) if self.board[i][j] != 0]
        inversions = sum(1 for a in range(len(flat)) for b in range(a + 1, len(flat)) if flat[a] > flat[b])
        return inversions % 2 == 0


class SearchAlgorithms:
    def __init__(self):
        self.steps_explanation = []
        self.nodes_expanded = 0
        self.time_taken = 0

    def reset_stats(self):
        self.steps_explanation = []
        self.nodes_expanded = 0
        self.time_taken = 0

    def get_path(self, state):
        path = []
        moves = []
        current = state
        while current.parent is not None:
            path.append(current)
            moves.append(current.move)
            current = current.parent
        path.append(current)
        path.reverse()
        moves.reverse()
        return path, moves

    def bfs(self, start_state):
        self.reset_stats()
        start_time = time.time()
        if start_state.is_goal():
            self.time_taken = time.time() - start_time
            return [start_state], []
        frontier = deque([start_state])
        explored = set()
        frontier_set = {str(start_state.board)}
        while frontier:
            state = frontier.popleft()
            frontier_set.discard(str(state.board))
            explored.add(str(state.board))
            self.nodes_expanded += 1
            self.steps_explanation.append(f"Node #{self.nodes_expanded} | Blank @ {state.blank_pos} | Depth {state.depth}")
            for move, new_board, new_blank in state.get_possible_moves():
                ns = PuzzleState(new_board, state, move, state.depth + 1)
                key = str(new_board)
                if key not in explored and key not in frontier_set:
                    if ns.is_goal():
                        self.time_taken = time.time() - start_time
                        return self.get_path(ns)
                    frontier.append(ns)
                    frontier_set.add(key)
                    self.steps_explanation[-1] += f" → {move}"
        self.time_taken = time.time() - start_time
        return None, None

    def dfs(self, start_state, max_depth=50):
        self.reset_stats()
        start_time = time.time()
        if start_state.is_goal():
            self.time_taken = time.time() - start_time
            return [start_state], []
        frontier = [start_state]
        explored = set()
        while frontier:
            state = frontier.pop()
            if str(state.board) in explored:
                continue
            explored.add(str(state.board))
            self.nodes_expanded += 1
            self.steps_explanation.append(f"Node #{self.nodes_expanded} | Depth {state.depth} | Blank @ {state.blank_pos}")
            if state.is_goal():
                self.time_taken = time.time() - start_time
                return self.get_path(state)
            if state.depth < max_depth:
                moves = state.get_possible_moves()
                moves.reverse()
                for move, new_board, _ in moves:
                    ns = PuzzleState(new_board, state, move, state.depth + 1)
                    if str(new_board) not in explored:
                        frontier.append(ns)
        self.time_taken = time.time() - start_time
        return None, None

    def ucs(self, start_state):
        self.reset_stats()
        start_time = time.time()
        if start_state.is_goal():
            self.time_taken = time.time() - start_time
            return [start_state], []
        frontier = []
        heapq.heappush(frontier, (0, start_state))
        explored = set()
        frontier_dict = {str(start_state.board): 0}
        while frontier:
            cost, state = heapq.heappop(frontier)
            if str(state.board) in explored:
                continue
            explored.add(str(state.board))
            self.nodes_expanded += 1
            self.steps_explanation.append(f"Node #{self.nodes_expanded} | Cost {cost} | Blank @ {state.blank_pos}")
            if state.is_goal():
                self.time_taken = time.time() - start_time
                return self.get_path(state)
            for move, new_board, new_blank in state.get_possible_moves():
                ns = PuzzleState(new_board, state, move, state.depth + 1, cost + 1)
                new_cost = cost + 1
                key = str(new_board)
                if key not in explored and (key not in frontier_dict or new_cost < frontier_dict[key]):
                    heapq.heappush(frontier, (new_cost, ns))
                    frontier_dict[key] = new_cost
        self.time_taken = time.time() - start_time
        return None, None

    def iddfs(self, start_state, max_depth=50):
        self.reset_stats()
        start_time = time.time()
        if start_state.is_goal():
            self.time_taken = time.time() - start_time
            return [start_state], []
        for depth in range(max_depth):
            self.steps_explanation.append(f"── Depth limit: {depth} ──")
            result = self._dls(start_state, depth, set())
            if result is not None:
                self.time_taken = time.time() - start_time
                return self.get_path(result)
        self.time_taken = time.time() - start_time
        return None, None

    def _dls(self, state, limit, visited):
        if state.is_goal():
            return state
        if limit == 0:
            return None
        key = str(state.board)
        if key in visited:
            return None
        visited.add(key)
        self.nodes_expanded += 1
        self.steps_explanation.append(f"Node #{self.nodes_expanded} | DLS depth {state.depth}/{limit} | Blank @ {state.blank_pos}")
        for move, new_board, _ in state.get_possible_moves():
            ns = PuzzleState(new_board, state, move, state.depth + 1)
            result = self._dls(ns, limit - 1, visited.copy())
            if result is not None:
                return result
        return None

    def astar(self, start_state, heuristic="manhattan"):
        self.reset_stats()
        start_time = time.time()
        if start_state.is_goal():
            self.time_taken = time.time() - start_time
            return [start_state], []
        h_fn = self.manhattan_distance if heuristic == "manhattan" else self.misplaced_tiles
        start_state.cost = h_fn(start_state.board)
        frontier = [start_state]
        explored = set()
        frontier_set = {str(start_state.board): start_state.cost}
        while frontier:
            state = heapq.heappop(frontier)
            if str(state.board) in explored:
                continue
            explored.add(str(state.board))
            self.nodes_expanded += 1
            h = h_fn(state.board)
            self.steps_explanation.append(f"Node #{self.nodes_expanded} | f={state.cost} g={state.depth} h={h} | Blank @ {state.blank_pos}")
            if state.is_goal():
                self.time_taken = time.time() - start_time
                return self.get_path(state)
            for move, new_board, _ in state.get_possible_moves():
                ns = PuzzleState(new_board, state, move, state.depth + 1)
                ns.cost = ns.depth + h_fn(new_board)
                key = str(new_board)
                if key not in explored and (key not in frontier_set or ns.cost < frontier_set[key]):
                    heapq.heappush(frontier, ns)
                    frontier_set[key] = ns.cost
        self.time_taken = time.time() - start_time
        return None, None

    def manhattan_distance(self, board):
        goal = {1: (0, 0), 2: (0, 1), 3: (0, 2), 4: (1, 0), 5: (1, 1), 6: (1, 2), 7: (2, 0), 8: (2, 1), 0: (2, 2)}
        return sum(abs(i - goal[board[i][j]][0]) + abs(j - goal[board[i][j]][1])
                   for i in range(3) for j in range(3) if board[i][j] != 0)

    def misplaced_tiles(self, board):
        goal = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
        return sum(1 for i in range(3) for j in range(3) if board[i][j] != 0 and board[i][j] != goal[i][j])


class PuzzleGame:
    TILE_SIZE = 110
    GAP = 6
    BOARD_PAD = 14

    C = {
        "bg":        "#08080f",
        "panel":     "#0e0e1a",
        "surface":   "#12121f",
        "border":    "#1e1e38",
        "accent":    "#a259ff",
        "accent2":   "#ff4d9e",
        "gold":      "#ffe066",
        "green":     "#00ffb3",
        "red":       "#ff4466",
        "blue":      "#00cfff",
        "orange":    "#ff8c42",
        "pink":      "#ff6bd6",
        "teal":      "#00e5c3",
        "lime":      "#b8ff3c",
        "text":      "#f0f0ff",
        "muted":     "#5a5a8a",
        "tile":      "#181830",
        "tile_h":    "#22224a",
        "tile_sel":  "#2e1a5e",
        "blank":     "#08080f",
        "num":       "#d0c8ff",
        "num_h":     "#ffffff",
    }

    TILE_COLORS = {
        1: ("#1a0a3a", "#a259ff", "#c89fff"),
        2: ("#0a1a3a", "#00cfff", "#80e8ff"),
        3: ("#0a2a1a", "#00ffb3", "#80ffd6"),
        4: ("#2a1a0a", "#ff8c42", "#ffc490"),
        5: ("#2a0a1a", "#ff4d9e", "#ff9fd0"),
        6: ("#1a2a0a", "#b8ff3c", "#deff99"),
        7: ("#2a0a2a", "#ff6bd6", "#ffb3ee"),
        8: ("#0a2a2a", "#00e5c3", "#80f5e0"),
    }

    ALGO_INFO = {
        "BFS":          ("Breadth-First Search",    "Optimal · Complete",     "O(b^d)", "High"),
        "DFS":          ("Depth-First Search",       "Not Optimal · Complete", "O(bd)",  "Low"),
        "UCS":          ("Uniform Cost Search",      "Optimal · Complete",     "O(b^d)", "High"),
        "IDDFS":        ("Iterative Deepening DFS",  "Optimal · Complete",     "O(bd)",  "Low"),
        "A* Manhattan": ("A* Manhattan Distance",    "Optimal · Complete",     "O(b^d)", "Moderate"),
        "A* Misplaced": ("A* Misplaced Tiles",       "Optimal · Complete",     "O(b^d)", "Moderate"),
    }

    def __init__(self, root):
        self.root = root
        self.root.title("8-Puzzle — AI Search Visualizer")
        self.root.configure(bg=self.C["bg"])
        self.root.resizable(True, True)

        self.board = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
        self.current_state = PuzzleState(self.board)
        self.solution_path = []
        self.solution_moves = []
        self.current_step = 0
        self.game_mode = "play"
        self.selected_tile = None
        self.move_count = 0
        self.search_alg = SearchAlgorithms()
        self.solving = False
        self.auto_play_id = None

        self._build_ui()
        self.shuffle_puzzle(25)
        self._center_window()

    def _center_window(self):
        self.root.update_idletasks()
        w = self.root.winfo_width()
        h = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() - w) // 2
        y = (self.root.winfo_screenheight() - h) // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _font(self, size, weight="normal", family="Courier"):
        return (family, size, weight)

    def _build_ui(self):
        self.root.geometry("1180x780")

        top = tk.Frame(self.root, bg=self.C["bg"], height=56)
        top.pack(fill=tk.X, padx=0, pady=0)
        top.pack_propagate(False)

        tk.Label(top, text="8", font=("Courier", 28, "bold"),
                 fg=self.C["accent"], bg=self.C["bg"]).pack(side=tk.LEFT, padx=(28, 0), pady=8)
        tk.Label(top, text="-PUZZLE", font=("Courier", 20, "bold"),
                 fg=self.C["text"], bg=self.C["bg"]).pack(side=tk.LEFT, pady=14)
        tk.Label(top, text="AI SEARCH VISUALIZER", font=("Courier", 10),
                 fg=self.C["muted"], bg=self.C["bg"]).pack(side=tk.LEFT, padx=18, pady=20)

        self.status_var = tk.StringVar(value="READY · PLAY MODE")
        tk.Label(top, textvariable=self.status_var, font=("Courier", 10, "bold"),
                 fg=self.C["green"], bg=self.C["bg"]).pack(side=tk.RIGHT, padx=28)

        sep = tk.Frame(self.root, bg=self.C["border"], height=1)
        sep.pack(fill=tk.X)

        body = tk.Frame(self.root, bg=self.C["bg"])
        body.pack(fill=tk.BOTH, expand=True, padx=20, pady=16)

        left = tk.Frame(body, bg=self.C["bg"], width=400)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 16))
        left.pack_propagate(False)

        mid = tk.Frame(body, bg=self.C["bg"], width=280)
        mid.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 16))
        mid.pack_propagate(False)

        right = tk.Frame(body, bg=self.C["bg"])
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_board(left)
        self._build_controls(left)
        self._build_algo_panel(mid)
        self._build_info_panel(right)

    def _build_board(self, parent):
        board_wrap = tk.Frame(parent, bg=self.C["bg"])
        board_wrap.pack(pady=(0, 12))

        board_size = 3 * self.TILE_SIZE + 2 * self.GAP + 2 * self.BOARD_PAD
        canvas_size = board_size + 4

        self.board_canvas = tk.Canvas(board_wrap, width=canvas_size, height=canvas_size,
                                      bg=self.C["bg"], highlightthickness=0)
        self.board_canvas.pack()

        self.board_canvas.bind("<Button-1>", self._canvas_click)
        self.board_canvas.bind("<Motion>", self._canvas_hover)
        self.board_canvas.bind("<Leave>", self._canvas_leave)

        self._hover_tile = None
        self._draw_board()

    def _tile_rect(self, row, col):
        x0 = self.BOARD_PAD + col * (self.TILE_SIZE + self.GAP) + 2
        y0 = self.BOARD_PAD + row * (self.TILE_SIZE + self.GAP) + 2
        return x0, y0, x0 + self.TILE_SIZE, y0 + self.TILE_SIZE

    def _get_tile_at(self, x, y):
        for i in range(3):
            for j in range(3):
                x0, y0, x1, y1 = self._tile_rect(i, j)
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return i, j
        return None, None

    def _draw_board(self):
        self.board_canvas.delete("all")
        goal = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
        bs = 3 * self.TILE_SIZE + 2 * self.GAP + 2 * self.BOARD_PAD
        r = 12
        self.board_canvas.create_rectangle(2, 2, bs + 2, bs + 2,
                                           fill=self.C["surface"], outline=self.C["border"],
                                           width=2)

        for i in range(3):
            for j in range(3):
                x0, y0, x1, y1 = self._tile_rect(i, j)
                val = self.board[i][j]
                is_blank = (val == 0)
                is_hover = self._hover_tile == (i, j)
                is_goal_pos = (goal[i][j] == val and not is_blank)
                is_adj = self._is_adjacent_to_blank(i, j)

                if is_blank:
                    fill = self.C["blank"]
                    outline = self.C["border"]
                    ow = 1
                elif is_hover and is_adj and self.game_mode == "play":
                    fill = self.C["tile_sel"]
                    outline = self.C["accent"]
                    ow = 2
                elif is_goal_pos:
                    fill = self.C["tile_h"]
                    outline = "#3a3a60"
                    ow = 1
                else:
                    fill = self.C["tile"]
                    outline = "#252538"
                    ow = 1

                cr = 10
                self._round_rect(x0, y0, x1, y1, cr, fill=fill, outline=outline, width=ow)

                if not is_blank:
                    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                    text_color = self.C["num_h"] if (is_hover and is_adj and self.game_mode == "play") else self.C["num"]
                    if is_goal_pos:
                        text_color = "#88ffc0"
                    self.board_canvas.create_text(cx, cy, text=str(val),
                                                  font=("Courier", 34, "bold"),
                                                  fill=text_color)
                    if is_adj and self.game_mode == "play":
                        arrow_map = self._move_arrow(i, j)
                        if arrow_map:
                            self.board_canvas.create_text(cx, cy + 34, text=arrow_map,
                                                          font=("Courier", 11),
                                                          fill=self.C["muted"])

        if self.solution_path and self.game_mode == "view_solution":
            total = len(self.solution_path) - 1
            prog_w = bs
            filled = int((self.current_step / max(total, 1)) * prog_w)
            self.board_canvas.create_rectangle(2, bs + 2, bs + 2, bs + 8,
                                               fill=self.C["surface"], outline="")
            self.board_canvas.create_rectangle(2, bs + 2, 2 + filled, bs + 8,
                                               fill=self.C["accent"], outline="")

    def _move_arrow(self, row, col):
        bi, bj = self.current_state.blank_pos
        if row == bi - 1 and col == bj:
            return "↓"
        if row == bi + 1 and col == bj:
            return "↑"
        if row == bi and col == bj - 1:
            return "→"
        if row == bi and col == bj + 1:
            return "←"
        return None

    def _round_rect(self, x0, y0, x1, y1, r, **kwargs):
        points = [
            x0 + r, y0, x1 - r, y0,
            x1, y0, x1, y0 + r,
            x1, y1 - r, x1, y1,
            x1 - r, y1, x0 + r, y1,
            x0, y1, x0, y1 - r,
            x0, y0 + r, x0, y0,
        ]
        self.board_canvas.create_polygon(points, smooth=True, **kwargs)

    def _is_adjacent_to_blank(self, row, col):
        bi, bj = self.current_state.blank_pos
        return (abs(row - bi) + abs(col - bj)) == 1

    def _canvas_hover(self, event):
        row, col = self._get_tile_at(event.x, event.y)
        if (row, col) != self._hover_tile:
            self._hover_tile = (row, col) if row is not None else None
            self._draw_board()

    def _canvas_leave(self, event):
        self._hover_tile = None
        self._draw_board()

    def _canvas_click(self, event):
        if self.game_mode != "play":
            return
        row, col = self._get_tile_at(event.x, event.y)
        if row is None:
            return
        self._try_move(row, col)

    def _try_move(self, row, col):
        if self.board[row][col] == 0:
            return
        bi, bj = self.current_state.blank_pos
        if not self._is_adjacent_to_blank(row, col):
            self._flash_status("Only adjacent tiles can move", error=True)
            return
        self.board[row][col], self.board[bi][bj] = self.board[bi][bj], self.board[row][col]
        self.current_state = PuzzleState([r[:] for r in self.board])
        self.move_count += 1
        self.solution_path = []
        self.solution_moves = []
        self.current_step = 0
        self._draw_board()
        self._update_move_counter()
        if self.current_state.is_goal():
            self._set_status(f"SOLVED! {self.move_count} moves", color=self.C["gold"])
            self._clear_info()
            self._append_to_log(f"🏆 Puzzle solved manually in {self.move_count} moves!\n")
        else:
            self._set_status(f"PLAY MODE · {self.move_count} moves")

    def _build_controls(self, parent):
        ctrl = tk.Frame(parent, bg=self.C["bg"])
        ctrl.pack(fill=tk.X, pady=(0, 10))

        row1 = tk.Frame(ctrl, bg=self.C["bg"])
        row1.pack(fill=tk.X, pady=(0, 6))

        self._btn(row1, "SHUFFLE", self.shuffle_puzzle_cmd,
                  self.C["accent"], side=tk.LEFT, expand=True)
        self._btn(row1, "RESET", self.reset_puzzle,
                  self.C["surface"], side=tk.LEFT, expand=True, padx=(6, 0))

        row2 = tk.Frame(ctrl, bg=self.C["bg"])
        row2.pack(fill=tk.X, pady=(0, 6))

        self.solve_btn = self._btn(row2, "▶  SOLVE", self.solve_puzzle,
                                   self.C["green"], fg=self.C["bg"], side=tk.LEFT, expand=True)
        self.mode_btn = self._btn(row2, "STEP VIEW", self.toggle_mode,
                                  self.C["blue"], fg=self.C["bg"],
                                  side=tk.LEFT, expand=True, padx=(6, 0))

        nav = tk.Frame(ctrl, bg=self.C["surface"])
        nav.pack(fill=tk.X, pady=(0, 6))
        nav.configure(highlightbackground=self.C["border"], highlightthickness=1)

        nav_inner = tk.Frame(nav, bg=self.C["surface"])
        nav_inner.pack(pady=8, padx=10)

        self.prev_btn = self._btn(nav_inner, "◀", self.prev_step,
                                  self.C["surface"], width=5, side=tk.LEFT)
        self.step_label = tk.Label(nav_inner, text="0 / 0",
                                   font=("Courier", 13, "bold"),
                                   fg=self.C["text"], bg=self.C["surface"],
                                   width=10)
        self.step_label.pack(side=tk.LEFT, padx=10)
        self.next_btn = self._btn(nav_inner, "▶", self.next_step,
                                  self.C["surface"], width=5, side=tk.LEFT)

        self.auto_btn = self._btn(nav_inner, "AUTO", self.toggle_auto,
                                  self.C["accent"], width=6, side=tk.LEFT,
                                  padx=(10, 0))

        stats_frame = tk.Frame(ctrl, bg=self.C["surface"])
        stats_frame.pack(fill=tk.X)
        stats_frame.configure(highlightbackground=self.C["border"], highlightthickness=1)

        stats_inner = tk.Frame(stats_frame, bg=self.C["surface"])
        stats_inner.pack(fill=tk.X, padx=12, pady=10)

        self.move_lbl = self._stat_row(stats_inner, "Moves", "0")
        self.nodes_lbl = self._stat_row(stats_inner, "Nodes Expanded", "—")
        self.time_lbl = self._stat_row(stats_inner, "Time", "—")
        self.sol_lbl = self._stat_row(stats_inner, "Solution Length", "—")
        self.h_lbl = self._stat_row(stats_inner, "Heuristic h(n)", "—")

    def _stat_row(self, parent, label, default):
        f = tk.Frame(parent, bg=self.C["surface"])
        f.pack(fill=tk.X, pady=1)
        tk.Label(f, text=label, font=("Courier", 9), fg=self.C["muted"],
                 bg=self.C["surface"], width=18, anchor="w").pack(side=tk.LEFT)
        val = tk.Label(f, text=default, font=("Courier", 9, "bold"),
                       fg=self.C["text"], bg=self.C["surface"], anchor="e")
        val.pack(side=tk.RIGHT)
        return val

    def _btn(self, parent, text, cmd, bg, fg=None, width=None, side=tk.LEFT,
             expand=False, padx=(0, 0)):
        if fg is None:
            fg = self.C["text"]
        kwargs = dict(text=text, command=cmd, bg=bg, fg=fg,
                      font=("Courier", 10, "bold"), relief=tk.FLAT,
                      cursor="hand2", bd=0, pady=8,
                      activebackground=bg, activeforeground=fg)
        if width:
            kwargs["width"] = width
        b = tk.Button(parent, **kwargs)
        b.pack(side=side, fill=tk.X, expand=expand,
               padx=padx if isinstance(padx, tuple) else (padx, 0))
        b.bind("<Enter>", lambda e, b=b, orig=bg: b.config(bg=self._lighten(orig)))
        b.bind("<Leave>", lambda e, b=b, orig=bg: b.config(bg=orig))
        return b

    def _lighten(self, hex_color):
        try:
            r = int(hex_color[1:3], 16)
            g = int(hex_color[3:5], 16)
            b = int(hex_color[5:7], 16)
            r = min(255, r + 30)
            g = min(255, g + 30)
            b = min(255, b + 30)
            return f"#{r:02x}{g:02x}{b:02x}"
        except Exception:
            return hex_color

    def _build_algo_panel(self, parent):
        tk.Label(parent, text="ALGORITHM", font=("Courier", 10, "bold"),
                 fg=self.C["muted"], bg=self.C["bg"]).pack(anchor="w", pady=(0, 6))

        self.algorithm = tk.StringVar(value="A* Manhattan")

        algos = [
            ("A* Manhattan", "A*", "Manhattan dist heuristic"),
            ("A* Misplaced", "A*", "Misplaced tiles heuristic"),
            ("BFS", "BFS", "Breadth-first search"),
            ("IDDFS", "IDA", "Iterative deepening"),
            ("UCS", "UCS", "Uniform cost search"),
            ("DFS", "DFS", "Depth-first search"),
        ]

        self.algo_frames = {}
        for val, short, desc in algos:
            f = tk.Frame(parent, bg=self.C["surface"], cursor="hand2")
            f.pack(fill=tk.X, pady=3)
            f.configure(highlightbackground=self.C["border"], highlightthickness=1)
            f.bind("<Button-1>", lambda e, v=val: self._select_algo(v))

            inner = tk.Frame(f, bg=self.C["surface"])
            inner.pack(fill=tk.X, padx=10, pady=8)
            inner.bind("<Button-1>", lambda e, v=val: self._select_algo(v))

            badge = tk.Label(inner, text=short, font=("Courier", 8, "bold"),
                             fg=self.C["bg"], bg=self.C["muted"],
                             padx=5, pady=1)
            badge.pack(side=tk.LEFT, padx=(0, 8))
            badge.bind("<Button-1>", lambda e, v=val: self._select_algo(v))

            right_f = tk.Frame(inner, bg=self.C["surface"])
            right_f.pack(side=tk.LEFT, fill=tk.X, expand=True)
            right_f.bind("<Button-1>", lambda e, v=val: self._select_algo(v))

            name_lbl = tk.Label(right_f, text=val, font=("Courier", 10, "bold"),
                                fg=self.C["text"], bg=self.C["surface"], anchor="w")
            name_lbl.pack(anchor="w")
            name_lbl.bind("<Button-1>", lambda e, v=val: self._select_algo(v))

            desc_lbl = tk.Label(right_f, text=desc, font=("Courier", 8),
                                fg=self.C["muted"], bg=self.C["surface"], anchor="w")
            desc_lbl.pack(anchor="w")
            desc_lbl.bind("<Button-1>", lambda e, v=val: self._select_algo(v))

            rb = tk.Radiobutton(inner, variable=self.algorithm, value=val,
                                bg=self.C["surface"], activebackground=self.C["surface"],
                                selectcolor=self.C["accent"], fg=self.C["accent"],
                                cursor="hand2", command=lambda v=val: self._select_algo(v))
            rb.pack(side=tk.RIGHT)

            self.algo_frames[val] = (f, badge, name_lbl, desc_lbl)

        tk.Label(parent, text="COMPLEXITY", font=("Courier", 10, "bold"),
                 fg=self.C["muted"], bg=self.C["bg"]).pack(anchor="w", pady=(18, 6))

        self.complexity_frame = tk.Frame(parent, bg=self.C["surface"])
        self.complexity_frame.pack(fill=tk.X)
        self.complexity_frame.configure(highlightbackground=self.C["border"], highlightthickness=1)

        inner = tk.Frame(self.complexity_frame, bg=self.C["surface"])
        inner.pack(padx=12, pady=10, fill=tk.X)

        self.c_name = self._info_row(inner, "Algorithm", "—")
        self.c_prop = self._info_row(inner, "Properties", "—")
        self.c_space = self._info_row(inner, "Space", "—")
        self.c_mem = self._info_row(inner, "Memory", "—")

        self._select_algo("A* Manhattan")

    def _info_row(self, parent, label, default):
        f = tk.Frame(parent, bg=self.C["surface"])
        f.pack(fill=tk.X, pady=2)
        tk.Label(f, text=label, font=("Courier", 9), fg=self.C["muted"],
                 bg=self.C["surface"], width=12, anchor="w").pack(side=tk.LEFT)
        v = tk.Label(f, text=default, font=("Courier", 9, "bold"),
                     fg=self.C["text"], bg=self.C["surface"], anchor="e", wraplength=150)
        v.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        return v

    def _select_algo(self, val):
        self.algorithm.set(val)
        for v, (f, badge, name_lbl, desc_lbl) in self.algo_frames.items():
            if v == val:
                f.configure(highlightbackground=self.C["accent"], highlightthickness=2)
                badge.configure(bg=self.C["accent"])
                name_lbl.configure(fg=self.C["accent"])
            else:
                f.configure(highlightbackground=self.C["border"], highlightthickness=1)
                badge.configure(bg=self.C["muted"])
                name_lbl.configure(fg=self.C["text"])
        info = self.ALGO_INFO.get(val, ("—", "—", "—", "—"))
        self.c_name.config(text=info[0])
        self.c_prop.config(text=info[1])
        self.c_space.config(text=info[2])
        self.c_mem.config(text=info[3])

    def _build_info_panel(self, parent):
        tk.Label(parent, text="SEARCH LOG", font=("Courier", 10, "bold"),
                 fg=self.C["muted"], bg=self.C["bg"]).pack(anchor="w", pady=(0, 6))

        tab_row = tk.Frame(parent, bg=self.C["bg"])
        tab_row.pack(fill=tk.X, pady=(0, 4))

        self.tab_var = tk.StringVar(value="log")
        tabs = [("Search Log", "log"), ("Solution Path", "sol"), ("How to Play", "help")]
        self.tab_btns = {}
        for label, key in tabs:
            b = tk.Button(tab_row, text=label, font=("Courier", 9, "bold"),
                          fg=self.C["muted"], bg=self.C["surface"],
                          relief=tk.FLAT, bd=0, padx=12, pady=5, cursor="hand2",
                          activebackground=self.C["surface"],
                          command=lambda k=key: self._switch_tab(k))
            b.pack(side=tk.LEFT, padx=(0, 4))
            self.tab_btns[key] = b

        self.text_frame = tk.Frame(parent, bg=self.C["surface"])
        self.text_frame.pack(fill=tk.BOTH, expand=True)
        self.text_frame.configure(highlightbackground=self.C["border"], highlightthickness=1)

        self.log_text = self._make_text(self.text_frame)
        self.sol_text = self._make_text(self.text_frame)
        self.help_text_widget = self._make_text(self.text_frame)

        help_content = (
            "8-PUZZLE AI SEARCH VISUALIZER\n"
            "══════════════════════════════\n\n"
            "PLAY MODE\n"
            "  Click any tile adjacent to the blank\n"
            "  space to move it. The goal state is:\n\n"
            "  ┌───┬───┬───┐\n"
            "  │ 1 │ 2 │ 3 │\n"
            "  ├───┼───┼───┤\n"
            "  │ 4 │ 5 │ 6 │\n"
            "  ├───┼───┼───┤\n"
            "  │ 7 │ 8 │   │\n"
            "  └───┴───┴───┘\n\n"
            "SOLVE\n"
            "  Select an algorithm and press SOLVE.\n"
            "  The AI finds the optimal solution and\n"
            "  logs every step.\n\n"
            "STEP VIEW\n"
            "  Navigate the solution step by step\n"
            "  using ◀ / ▶ or AUTO playback.\n\n"
            "ALGORITHMS\n"
            "  A* Manhattan — fastest, uses distance\n"
            "  A* Misplaced — counts wrong tiles\n"
            "  BFS           — level by level\n"
            "  IDDFS         — iterative deepening\n"
            "  UCS           — uniform cost\n"
            "  DFS           — depth first (not optimal)\n\n"
            "TILE COLORS\n"
            "  Green tint — tile is in correct position\n"
            "  Purple highlight — movable tile (hover)\n"
        )
        self.help_text_widget.config(state=tk.NORMAL)
        self.help_text_widget.insert("1.0", help_content)
        self.help_text_widget.config(state=tk.DISABLED)

        self._switch_tab("log")

    def _make_text(self, parent):
        f = tk.Frame(parent, bg=self.C["surface"])
        sb = tk.Scrollbar(f, bg=self.C["surface"], troughcolor=self.C["bg"])
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        t = tk.Text(f, font=("Courier", 9), bg=self.C["surface"],
                    fg=self.C["text"], relief=tk.FLAT, bd=0,
                    wrap=tk.WORD, yscrollcommand=sb.set,
                    selectbackground=self.C["accent"],
                    insertbackground=self.C["text"],
                    padx=10, pady=10)
        t.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.config(command=t.yview)
        return t

    def _switch_tab(self, key):
        self.tab_var.set(key)
        widgets = {"log": self.log_text, "sol": self.sol_text, "help": self.help_text_widget}
        for k, (frame_parent, widget) in {
            "log": (self.text_frame, self.log_text),
            "sol": (self.text_frame, self.sol_text),
            "help": (self.text_frame, self.help_text_widget),
        }.items():
            widget.master.pack_forget()
        frame = widgets[key].master
        frame.pack(fill=tk.BOTH, expand=True)

        for k, b in self.tab_btns.items():
            if k == key:
                b.configure(fg=self.C["accent"], bg=self.C["border"])
            else:
                b.configure(fg=self.C["muted"], bg=self.C["surface"])

    def _set_status(self, text, color=None):
        self.status_var.set(text.upper())

    def _flash_status(self, text, error=False):
        color = self.C["red"] if error else self.C["gold"]
        self._set_status(text, color)
        self.root.after(1800, lambda: self._set_status(
            f"{'VIEW' if self.game_mode == 'view_solution' else 'PLAY'} MODE · {self.move_count} moves"
        ))

    def _update_move_counter(self):
        self.move_lbl.config(text=str(self.move_count))
        alg = SearchAlgorithms()
        h = alg.manhattan_distance(self.board)
        self.h_lbl.config(text=str(h))

    def _append_to_log(self, text):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, text)
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _clear_info(self):
        for t in [self.log_text, self.sol_text]:
            t.config(state=tk.NORMAL)
            t.delete("1.0", tk.END)
            t.config(state=tk.DISABLED)

    def shuffle_puzzle(self, n=25):
        if self.auto_play_id:
            self.root.after_cancel(self.auto_play_id)
            self.auto_play_id = None
        self.board = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
        self.current_state = PuzzleState([r[:] for r in self.board])
        prev_blank = None
        for _ in range(n):
            moves = self.current_state.get_possible_moves()
            moves = [m for m in moves if m[2] != prev_blank]
            if not moves:
                break
            _, new_board, new_blank = random.choice(moves)
            prev_blank = self.current_state.blank_pos
            self.board = new_board
            self.current_state = PuzzleState([r[:] for r in self.board])
        self.solution_path = []
        self.solution_moves = []
        self.current_step = 0
        self.move_count = 0
        self.game_mode = "play"
        self._draw_board()
        self._update_move_counter()
        self._clear_info()
        self.nodes_lbl.config(text="—")
        self.time_lbl.config(text="—")
        self.sol_lbl.config(text="—")
        self.step_label.config(text="0 / 0")
        self._set_status("READY · PLAY MODE")
        self._append_to_log("Puzzle shuffled. Ready.\n")

    def shuffle_puzzle_cmd(self):
        self.shuffle_puzzle(28)

    def reset_puzzle(self):
        if self.auto_play_id:
            self.root.after_cancel(self.auto_play_id)
            self.auto_play_id = None
        self.board = [[1, 2, 3], [4, 5, 6], [7, 8, 0]]
        self.current_state = PuzzleState([r[:] for r in self.board])
        self.solution_path = []
        self.solution_moves = []
        self.current_step = 0
        self.move_count = 0
        self.game_mode = "play"
        self._draw_board()
        self._update_move_counter()
        self._clear_info()
        self.nodes_lbl.config(text="—")
        self.time_lbl.config(text="—")
        self.sol_lbl.config(text="—")
        self.step_label.config(text="0 / 0")
        self._set_status("RESET · PLAY MODE")
        self._append_to_log("Puzzle reset to goal state.\n")

    def solve_puzzle(self):
        if self.solving:
            return
        if self.auto_play_id:
            self.root.after_cancel(self.auto_play_id)
            self.auto_play_id = None
        if not self.current_state.is_solvable():
            self._append_to_log("ERROR: This configuration is not solvable.\n")
            self._set_status("NOT SOLVABLE")
            return
        alg = self.algorithm.get()
        self._clear_info()
        self._append_to_log(f"Running {alg}...\n")
        self._append_to_log("─" * 36 + "\n")
        self._set_status(f"SOLVING WITH {alg}...")
        self.root.update()
        self.solving = True
        fn_map = {
            "BFS":          lambda: self.search_alg.bfs(self.current_state),
            "DFS":          lambda: self.search_alg.dfs(self.current_state),
            "UCS":          lambda: self.search_alg.ucs(self.current_state),
            "IDDFS":        lambda: self.search_alg.iddfs(self.current_state),
            "A* Manhattan": lambda: self.search_alg.astar(self.current_state, "manhattan"),
            "A* Misplaced": lambda: self.search_alg.astar(self.current_state, "misplaced"),
        }
        path, moves = fn_map[alg]()
        self.solving = False
        if path is None:
            self._append_to_log("No solution found.\n")
            self._set_status("NO SOLUTION FOUND")
            self.nodes_lbl.config(text=str(self.search_alg.nodes_expanded))
            self.time_lbl.config(text=f"{self.search_alg.time_taken:.4f}s")
            return
        self.solution_path = path
        self.solution_moves = moves if moves else []
        self.current_step = 0
        self.nodes_lbl.config(text=str(self.search_alg.nodes_expanded))
        self.time_lbl.config(text=f"{self.search_alg.time_taken:.4f}s")
        self.sol_lbl.config(text=f"{len(self.solution_moves)} moves")
        self.step_label.config(text=f"0 / {len(self.solution_moves)}")
        self._populate_log(alg)
        self._populate_solution(alg)
        self._set_status(f"SOLVED · {len(self.solution_moves)} MOVES · {self.search_alg.nodes_expanded} NODES")
        self.game_mode = "view_solution"
        self._draw_board()

    def _populate_log(self, alg):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.insert(tk.END, f"Algorithm : {alg}\n")
        self.log_text.insert(tk.END, f"Nodes     : {self.search_alg.nodes_expanded}\n")
        self.log_text.insert(tk.END, f"Time      : {self.search_alg.time_taken:.4f}s\n")
        self.log_text.insert(tk.END, f"Solution  : {len(self.solution_moves)} moves\n")
        self.log_text.insert(tk.END, "─" * 36 + "\n\n")
        shown = self.search_alg.steps_explanation[:200]
        for s in shown:
            self.log_text.insert(tk.END, s + "\n")
        if len(self.search_alg.steps_explanation) > 200:
            remaining = len(self.search_alg.steps_explanation) - 200
            self.log_text.insert(tk.END, f"\n... +{remaining} more steps (truncated)\n")
        self.log_text.see("1.0")
        self.log_text.config(state=tk.DISABLED)

    def _populate_solution(self, alg):
        self.sol_text.config(state=tk.NORMAL)
        self.sol_text.delete("1.0", tk.END)
        self.sol_text.insert(tk.END, f"Solution Path — {alg}\n")
        self.sol_text.insert(tk.END, f"Total moves: {len(self.solution_moves)}\n")
        self.sol_text.insert(tk.END, "─" * 36 + "\n\n")
        for i, (mv, state) in enumerate(zip(self.solution_moves, self.solution_path[1:])):
            self.sol_text.insert(tk.END, f"Step {i+1:3d}: {mv}\n")
            board_str = state.display()
            for line in board_str.strip().split("\n"):
                self.sol_text.insert(tk.END, f"         {line}\n")
            self.sol_text.insert(tk.END, "\n")
        self.sol_text.see("1.0")
        self.sol_text.config(state=tk.DISABLED)

    def toggle_mode(self):
        if self.game_mode == "play":
            if not self.solution_path:
                self._flash_status("Solve the puzzle first", error=True)
                return
            self.game_mode = "view_solution"
            self._set_status("STEP VIEW MODE")
        else:
            self.game_mode = "play"
            if self.auto_play_id:
                self.root.after_cancel(self.auto_play_id)
                self.auto_play_id = None
            self._set_status(f"PLAY MODE · {self.move_count} moves")
        self._draw_board()

    def prev_step(self):
        if self.current_step > 0 and self.solution_path:
            self.current_step -= 1
            self.board = [r[:] for r in self.solution_path[self.current_step].board]
            self.current_state = PuzzleState([r[:] for r in self.board])
            self._draw_board()
            total = len(self.solution_moves)
            self.step_label.config(text=f"{self.current_step} / {total}")

    def next_step(self):
        if self.solution_path and self.current_step < len(self.solution_path) - 1:
            self.current_step += 1
            self.board = [r[:] for r in self.solution_path[self.current_step].board]
            self.current_state = PuzzleState([r[:] for r in self.board])
            self._draw_board()
            total = len(self.solution_moves)
            self.step_label.config(text=f"{self.current_step} / {total}")
            if self.current_step == len(self.solution_path) - 1:
                self._set_status("SOLUTION COMPLETE")
                if self.auto_play_id:
                    self.root.after_cancel(self.auto_play_id)
                    self.auto_play_id = None
                    self.auto_btn.config(text="AUTO")

    def toggle_auto(self):
        if self.auto_play_id:
            self.root.after_cancel(self.auto_play_id)
            self.auto_play_id = None
            self.auto_btn.config(text="AUTO")
        else:
            if not self.solution_path:
                self._flash_status("No solution loaded", error=True)
                return
            if self.current_step >= len(self.solution_path) - 1:
                self.current_step = 0
                self.board = [r[:] for r in self.solution_path[0].board]
                self.current_state = PuzzleState([r[:] for r in self.board])
                self._draw_board()
            self.game_mode = "view_solution"
            self.auto_btn.config(text="STOP")
            self._auto_step()

    def _auto_step(self):
        if self.current_step < len(self.solution_path) - 1:
            self.next_step()
            self.auto_play_id = self.root.after(480, self._auto_step)
        else:
            self.auto_play_id = None
            self.auto_btn.config(text="AUTO")


def main():
    root = tk.Tk()
    app = PuzzleGame(root)
    root.mainloop()


if __name__ == "__main__":
    main()