import numpy as np
import random

W, H = 8, 16

FIGURES = [
    [(0, 0), (-1, 0), (1, 0), (2, 0)],   # I
    [(0, 0), (1, 0), (0, 1), (1, 1)],     # O
    [(-1, 0), (0, 0), (1, 0), (0, -1)],   # T
    [(-1, 0), (0, 0), (0, 1), (1, 1)],    # S
    [(1, 0), (0, 0), (0, 1), (-1, 1)],    # Z
    [(-1, 0), (0, 0), (0, -1), (1, -1)],  # J
    [(1, 0), (0, 0), (0, -1), (-1, -1)]   # L
]

class TetrisEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        self.field = np.zeros((H, W), dtype=np.int8)
        self.current_piece = None
        self.current_piece_idx = 0
        self.current_pos = [0, 0]
        self.game_over = False
        self.lines_cleared_total = 0
        self._spawn_piece()
        return self._get_state()

    def _spawn_piece(self):
        self.current_piece_idx = random.randint(0, 6)
        self.current_piece = FIGURES[self.current_piece_idx]
        self.current_pos = [W // 2, 1]
        if self._check_collision(self.current_piece, self.current_pos):
            self.game_over = True

    def _check_collision(self, piece, pos):
        px, py = pos
        for dx, dy in piece:
            nx, ny = px + dx, py + dy
            if nx < 0 or nx >= W or ny >= H or (ny >= 0 and self.field[ny][nx]):
                return True
        return False

    def _get_state(self):
        """
        12 эвристик + 7 one-hot фигур = 19 чисел.
        """
        heights = []
        for x in range(W):
            h = 0
            for y in range(H):
                if self.field[y][x] != 0:
                    h = H - y
                    break
            heights.append(h)

        holes = 0
        for x in range(W):
            block_found = False
            for y in range(H):
                if self.field[y][x] != 0:
                    block_found = True
                elif block_found:
                    holes += 1

        bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(W - 1))
        complete_lines = sum(1 for y in range(H) if np.all(self.field[y] != 0))
        max_height = max(heights) if heights else 0

        # One-hot для фигуры
        fig_one_hot = [0] * 7
        fig_one_hot[self.current_piece_idx] = 1

        return np.array(heights + [holes, bumpiness, complete_lines, max_height] + fig_one_hot, dtype=np.float32)

    def step(self, action):
        if self.game_over:
            return self._get_state(), -10, True

        target_x, target_rot = action

        fig = list(self.current_piece)
        for _ in range(target_rot % 4):
            cx, cy = fig[0]
            fig = [(cx - (y - cy), cy + (x - cx)) for (x, y) in fig]

        min_x = min(x for x, y in fig)
        fig = [(x - min_x + target_x, y) for (x, y) in fig]

        if any(x < 0 or x >= W for (x, y) in fig):
            return self._get_state(), -1, self.game_over
        if self._check_collision(fig, [target_x, 1]):
            return self._get_state(), -1, self.game_over

        pos_y = 1
        while not self._check_collision(fig, [target_x, pos_y + 1]):
            pos_y += 1

        for dx, dy in fig:
            nx, ny = target_x + dx, pos_y + dy
            if 0 <= ny < H and 0 <= nx < W:
                self.field[ny][nx] = 1

        lines_cleared = 0
        for y in range(H - 1, -1, -1):
            if np.all(self.field[y] == 1):
                lines_cleared += 1
                self.field = np.delete(self.field, y, axis=0)
                self.field = np.vstack([np.zeros((1, W), dtype=np.int8), self.field])

        self.lines_cleared_total += lines_cleared
        if np.any(self.field[0] == 1):
            self.game_over = True

        # НАГРАДА
        reward = 0
        if lines_cleared == 1: reward += 100
        elif lines_cleared == 2: reward += 300
        elif lines_cleared == 3: reward += 700
        elif lines_cleared == 4: reward += 1500
        
        max_h = self._max_height()
        if max_h > 10:
            reward -= (max_h - 10) * 2
            
        reward -= self._count_holes() * 0.05

        if not self.game_over:
            self._spawn_piece()

        return self._get_state(), reward, self.game_over

    def _max_height(self):
        heights = []
        for x in range(W):
            for y in range(H):
                if self.field[y][x]:
                    heights.append(H - y)
                    break
            else:
                heights.append(0)
        return max(heights) if heights else 0

    def _count_holes(self):
        holes = 0
        for x in range(W):
            block_found = False
            for y in range(H):
                if self.field[y][x]:
                    block_found = True
                elif block_found:
                    holes += 1
        return holes