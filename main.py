import itertools, math
import torch
import pygame

N = 16
DX = 1.0 / N
DT = 1 / 120
SUB = 2
GRAV = 9.8
FLIP = 0.95
ITERS = 80
DRIFT = 1.0

torch.set_grad_enabled(False)

OFF = [torch.tensor([0.0, 0.5, 0.5]), torch.tensor([0.5, 0.0, 0.5]), torch.tensor([0.5, 0.5, 0.0])]
SHAPE = [(N + 1, N, N), (N, N + 1, N), (N, N, N + 1)]
CENTER = torch.tensor([0.5, 0.5, 0.5])
CORNERS = [torch.tensor(c) for c in itertools.product([0, 1], repeat=3)]

# solid walls
CNT = torch.full((N, N, N), 6.0)
CNT[0] -= 1; CNT[-1] -= 1
CNT[:, 0] -= 1; CNT[:, -1] -= 1
CNT[:, :, 0] -= 1; CNT[:, :, -1] -= 1


def spawn():
    s = DX / 2
    g = torch.stack(torch.meshgrid(
        torch.arange(s / 2, 0.45, s),
        torch.arange(s / 2, 1.0, s),
        torch.arange(s / 2, 0.7, s), indexing="ij"), -1).reshape(-1, 3)
    g += (torch.rand_like(g) - 0.5) * s * 0.5
    return g.clamp(1e-3, 1 - 1e-3), torch.zeros_like(g)


def stencil(pos, off, shape):
    g = pos / DX - off
    base = g.floor().long()
    f = g - base
    lim = torch.tensor(shape)
    out = []
    for d in CORNERS:
        idx = base + d
        w = torch.where(d == 1, f, 1 - f).prod(1)
        ok = ((idx >= 0) & (idx < lim)).all(1)
        idx = torch.minimum(idx.clamp(min=0), lim - 1)
        out.append(((idx[:, 0], idx[:, 1], idx[:, 2]), w * ok))
    return out


def splat(st, val, shape):
    num, den = torch.zeros(shape), torch.zeros(shape)
    for i, w in st:
        num.index_put_(i, val * w, accumulate=True)
        den.index_put_(i, w, accumulate=True)
    return num / den.clamp(min=1e-9), den


def gather(st, field, valid):
    num = den = 0
    for i, w in st:
        wv = w * valid[i]
        num = num + field[i] * wv
        den = den + wv
    return num / den.clamp(min=1e-9), den > 0


def walls(u, v, w):
    u[0] = 0; u[N] = 0
    v[:, 0] = 0; v[:, N] = 0
    w[:, :, 0] = 0; w[:, :, N] = 0


def nsum(p):
    s = torch.zeros_like(p)
    s[1:] += p[:-1]; s[:-1] += p[1:]
    s[:, 1:] += p[:, :-1]; s[:, :-1] += p[:, 1:]
    s[:, :, 1:] += p[:, :, :-1]; s[:, :, :-1] += p[:, :, 1:]
    return s


def step(pos, vel, gvec, d0):
    st = [stencil(pos, OFF[a], SHAPE[a]) for a in range(3)]

    # p2g
    grid, valid = [], []
    for a in range(3):
        f, den = splat(st[a], vel[:, a], SHAPE[a])
        grid.append(f)
        valid.append((den > 0).float())
    old = [g.clone() for g in grid]

    # gravity
    for a in range(3):
        grid[a] += DT * GRAV * gvec[a]
    u, v, w = grid
    walls(u, v, w)

    # fluid cells
    c = (pos / DX).long().clamp(0, N - 1)
    fluid = torch.zeros(N, N, N)
    fluid[c[:, 0], c[:, 1], c[:, 2]] = 1

    # density
    dens = torch.zeros(N, N, N)
    for i, wt in stencil(pos, CENTER, (N, N, N)):
        dens.index_put_(i, wt, accumulate=True)
    if d0 is None:
        d0 = dens[fluid > 0].mean()

    # pressure
    div = (u[1:] - u[:-1] + v[:, 1:] - v[:, :-1] + w[:, :, 1:] - w[:, :, :-1]) / DX
    div -= DRIFT * ((dens - d0) / d0).clamp(min=0) / (DT * 8)
    rhs = div * DX * DX / DT
    p = torch.zeros(N, N, N)
    for _ in range(ITERS):
        p = (nsum(p) - rhs) / CNT * fluid
    s = DT / DX
    u[1:N] -= s * (p[1:] - p[:-1])
    v[:, 1:N] -= s * (p[:, 1:] - p[:, :-1])
    w[:, :, 1:N] -= s * (p[:, :, 1:] - p[:, :, :-1])
    walls(u, v, w)

    # g2p
    new = torch.empty_like(vel)
    for a in range(3):
        pic, has = gather(st[a], grid[a], valid[a])
        dv, _ = gather(st[a], grid[a] - old[a], valid[a])
        mix = (1 - FLIP) * pic + FLIP * (vel[:, a] + dv)
        new[:, a] = torch.where(has, mix, vel[:, a])

    # advect
    pos = pos + new * DT
    hit = (pos < 1e-3) | (pos > 1 - 1e-3)
    pos = pos.clamp(1e-3, 1 - 1e-3)
    new = torch.where(hit, torch.zeros(()), new)
    return pos, new, d0


def voxels(pos):
    c = (pos / DX).long().clamp(0, N - 1)
    flat = c[:, 0] * N * N + c[:, 1] * N + c[:, 2]
    return torch.bincount(flat, minlength=N ** 3).reshape(N, N, N) >= 2


def project(pts, yaw, pitch, size):
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    x1 = x * math.cos(yaw) - y * math.sin(yaw)
    y1 = x * math.sin(yaw) + y * math.cos(yaw)
    y2 = y1 * math.cos(pitch) - z * math.sin(pitch)
    z2 = y1 * math.sin(pitch) + z * math.cos(pitch)
    k = size * 0.55
    return size / 2 + x1 * k, size / 2 - z2 * k, y2


def main():
    pygame.init()
    S = 800
    screen = pygame.display.set_mode((S, S))
    pygame.display.set_caption("bob flip")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 22)

    ijk = torch.stack(torch.meshgrid(*[torch.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cells = (ijk + 0.5) / N - 0.5

    pos, vel = spawn()
    d0 = None
    yaw, pitch = 0.7, 0.35
    tilt = [0.0, 0.0]
    parts = False
    drag = None

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                pos, vel = spawn()
                d0 = None
            if e.type == pygame.KEYDOWN and e.key == pygame.K_p:
                parts = not parts
            if e.type == pygame.MOUSEBUTTONDOWN:
                drag = e.pos
            if e.type == pygame.MOUSEBUTTONUP:
                drag = None
            if e.type == pygame.MOUSEMOTION and drag:
                yaw += (e.pos[0] - drag[0]) * 0.01
                pitch = max(-1.4, min(1.4, pitch + (e.pos[1] - drag[1]) * 0.01))
                drag = e.pos

        # tilt
        k = pygame.key.get_pressed()
        tx = k[pygame.K_RIGHT] - k[pygame.K_LEFT]
        ty = k[pygame.K_UP] - k[pygame.K_DOWN]
        tilt[0] += (tx * 0.8 - tilt[0]) * 0.1
        tilt[1] += (ty * 0.8 - tilt[1]) * 0.1
        g = torch.tensor([tilt[0], tilt[1], -1.0])
        g = g / g.norm()

        for _ in range(SUB):
            pos, vel, d0 = step(pos, vel, g, d0)

        # draw
        screen.fill((8, 10, 14))
        if parts:
            sx, sy, dz = project(pos - 0.5, yaw, pitch, S)
            for i in dz.argsort(descending=True).tolist():
                pygame.draw.circle(screen, (120, 190, 255), (int(sx[i]), int(sy[i])), 2)
        else:
            on = voxels(pos).reshape(-1)
            sx, sy, dz = project(cells, yaw, pitch, S)
            for i in dz.argsort(descending=True).tolist():
                if on[i]:
                    shade = 0.6 + 0.4 * (0.5 - dz[i].item())
                    col = (int(120 * shade), int(190 * shade), min(255, int(255 * shade)))
                    pygame.draw.circle(screen, col, (int(sx[i]), int(sy[i])), 6)
                else:
                    pygame.draw.circle(screen, (30, 34, 44), (int(sx[i]), int(sy[i])), 1)

        info = f"{clock.get_fps():.0f} fps   {len(pos)} particles   drag: rotate  arrows: tilt  space: reset  p: particles"
        screen.blit(font.render(info, True, (160, 170, 190)), (10, 10))
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()