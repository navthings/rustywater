use macroquad::prelude::*;
use macroquad::ui::{hash, root_ui, widgets, Skin};
use rayon::prelude::*;

fn window_conf() -> Conf {
    Conf {
        window_title: "fluid sim".to_owned(),
        window_width: 1440,
        window_height: 600,
        window_resizable: true,
        sample_count: 4,
        ..Default::default()
    }
}

const NX: usize = 1200;
const NY: usize = 360;
const PANEL_H: f32 = 150.0;   // height of the control panel under the sim

const CIX: [f64; 9] = [0.0, 0.0, 0.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
const CIY: [f64; 9] = [0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0];
const WI: [f64; 9] = [4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/36.0, 1.0/36.0, 1.0/9.0, 1.0/36.0, 1.0/36.0];
const OPP: [usize; 9] = [0, 2, 1, 6, 8, 7, 3, 5, 4];

// everything the user can change from the panel
struct Settings {
    steps_per_frame: f32, // sim speed
    u0: f32,              // peak inflow speed
    re: f32,              // Reynolds number (based on disk radius)
    radius: f32,          // disk radius, in cells
    n_disks: f32,         // how many disks
    colour_max: f32,      // speed (as a multiple of u0) that shows as darkest red
    paused: bool,
}

#[macroquad::main(window_conf)]
async fn main() {
    rand::srand(miniquad::date::now() as u64);
    let skin = dark_skin();
    root_ui().push_skin(&skin);

    let mut s = Settings {
        steps_per_frame: 4.0,
        u0: 0.1,
        re: 60.0,
        radius: 18.0,
        n_disks: 16.0,
        colour_max: 2.2,
        paused: false,
    };

    let mut sim = Sim::new(s.radius as f64, s.n_disks as usize);

    let mut image = Image::gen_image_color(NX as u16, NY as u16, BLACK);
    let texture = Texture2D::from_image(&image);
    texture.set_filter(FilterMode::Linear);

    loop {
        let u0 = s.u0 as f64;
        let nu = u0 * s.radius as f64 / s.re as f64;
        let tau = (3.0 * nu + 0.5).max(0.505);

        // SIMULATE
        if !s.paused {
            for _ in 0..(s.steps_per_frame as usize) {
                sim.step(tau, u0);
            }
        }

        // DRAW THE FLOW
        for y in 0..NY {
            for x in 0..NX {
                let idx = y * NX + x;
                let colour = if sim.obstacle[idx] {
                    reds(0.0)
                } else {
                    let ux = sim.ux[idx];
                    let uy = sim.uy[idx];
                    let speed = (ux * ux + uy * uy).sqrt();
                    let t = (speed / (s.colour_max as f64 * u0)).min(1.0) as f32;
                    reds(t)
                };
                image.set_pixel(x as u32, y as u32, colour);
            }
        }
        texture.update(&image);

        let scale = (screen_width() / NX as f32).min((screen_height() - PANEL_H) / NY as f32);
        let sim_w = NX as f32 * scale;
        let sim_h = NY as f32 * scale;
        let off_x = (screen_width() - sim_w) / 2.0;

        clear_background(Color::new(0.07, 0.07, 0.09, 1.0));
        draw_texture_ex(
            &texture,
            off_x,
            0.0,
            WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(sim_w, sim_h)),
                ..Default::default()
            },
        );
        for (cx, cy) in &sim.disks {
            draw_circle(
                off_x + (*cx as f32 + 0.5) * scale,
                (*cy as f32 + 0.5) * scale,
                sim.radius as f32 * scale,
                BLACK,
            );
        }

        // CONTROL PANEL
        let panel_y = sim_h + 12.0; // panel sits right under the sim
        let mut reset = false;

        let col_w = screen_width() / 2.0;

        // left column: things that change live
        widgets::Group::new(hash!(), vec2(col_w, PANEL_H))
            .position(vec2(0.0, panel_y))
            .ui(&mut *root_ui(), |ui| {
                ui.label(None, "FLOW (live)");
                ui.slider(hash!(), "sim speed", 1.0..40.0, &mut s.steps_per_frame);
                ui.slider(hash!(), "inflow", 0.02..0.15, &mut s.u0);
                ui.slider(hash!(), "reynolds", 10.0..150.0, &mut s.re);
                ui.slider(hash!(), "colours", 1.0..4.0, &mut s.colour_max);
            });

        // right column: things that need a reset
        widgets::Group::new(hash!(), vec2(col_w, PANEL_H))
            .position(vec2(col_w, panel_y))
            .ui(&mut *root_ui(), |ui| {
                ui.label(None, "DISKS (press reset to apply)");
                ui.slider(hash!(), "radius", 4.0..40.0, &mut s.radius);
                ui.slider(hash!(), "disks", 1.0..40.0, &mut s.n_disks);
                if ui.button(None, if s.paused { "  play  " } else { "  pause  " }) {
                    s.paused = !s.paused;
                }
                ui.same_line(0.0);
                if ui.button(None, "  reset  ") {
                    reset = true;
                }
            });

        // stats in the top-left corner of the sim
        let stats = format!(
            "step {}   tau {:.3}   {} disks   {:.0} fps",
            sim.step_count,
            tau,
            sim.disks.len(),
            get_fps()
        );
        let stats_w = measure_text(&stats, None, 20, 1.0).width + 16.0;
        draw_rectangle(off_x, 0.0, stats_w, 26.0, Color::new(0.0, 0.0, 0.0, 0.55));
        draw_text(&stats, off_x + 8.0, 18.0, 20.0, WHITE);
        if tau <= 0.505 {
            draw_text(
                "tau too low: lower Re or raise radius/speed",
                off_x + 8.0,
                42.0,
                20.0,
                Color::new(1.0, 0.85, 0.3, 1.0),
            );
        }

        if reset {
            sim = Sim::new(s.radius as f64, s.n_disks as usize);
        }

        next_frame().await;
    }
}

struct Sim {
    f: Vec<[f64; 9]>,
    f_next: Vec<[f64; 9]>,
    rho: Vec<f64>,
    ux: Vec<f64>,
    uy: Vec<f64>,
    obstacle: Vec<bool>,
    disks: Vec<(f64, f64)>,
    radius: f64,
    step_count: usize,
}

impl Sim {
    // new tunnel with still air and a fresh random disk layout
    fn new(radius: f64, n_disks: usize) -> Sim {
        let gap = (radius * 0.5).max(5.0); // min space between disks and from the walls

        let mut disks: Vec<(f64, f64)> = Vec::new();
        let x_min = NX as f64 * 0.2;
        let x_max = NX as f64 * 0.42;
        let y_min = radius + gap;
        let y_max = NY as f64 - radius - gap;
        let mut tries = 0;
        while disks.len() < n_disks && tries < 10_000 && y_max > y_min {
            tries += 1;
            let x = rand::gen_range(x_min, x_max);
            let y = rand::gen_range(y_min, y_max);
            let fits = disks.iter().all(|(dx, dy)| {
                let d = ((x - dx).powi(2) + (y - dy).powi(2)).sqrt();
                d > 2.0 * radius + gap
            });
            if fits {
                disks.push((x, y));
            }
        }

        let mut obstacle = vec![false; NX * NY];
        for y in 0..NY {
            for x in 0..NX {
                if y == 0 || y == NY - 1 {
                    obstacle[y * NX + x] = true; // channel walls
                }
                for (cx, cy) in &disks {
                    let dx = x as f64 - cx;
                    let dy = y as f64 - cy;
                    if dx * dx + dy * dy < radius * radius {
                        obstacle[y * NX + x] = true;
                    }
                }
            }
        }

        Sim {
            f: vec![f_eq(1.0, 0.0, 0.0); NX * NY],
            f_next: vec![[0.0; 9]; NX * NY],
            rho: vec![1.0; NX * NY],
            ux: vec![0.0; NX * NY],
            uy: vec![0.0; NX * NY],
            obstacle,
            disks,
            radius,
            step_count: 0,
        }
    }

    fn step(&mut self, tau: f64, u0: f64) {
        self.step_count += 1;
        let ramp = (self.step_count as f64 / 3000.0).min(1.0);
        let obstacle = &self.obstacle;

        // MACROS + COLLIDE + BOUNCE-BACK
        self.f
            .par_iter_mut()
            .zip(self.rho.par_iter_mut())
            .zip(self.ux.par_iter_mut())
            .zip(self.uy.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((cell, rho_out), ux_out), uy_out))| {
                let mut rho = 0.0;
                let mut mx = 0.0;
                let mut my = 0.0;
                for k in 0..9 {
                    rho += cell[k];
                    mx += CIX[k] * cell[k];
                    my += CIY[k] * cell[k];
                }
                let ux = mx / rho;
                let uy = my / rho;
                *rho_out = rho;
                *ux_out = ux;
                *uy_out = uy;

                if obstacle[i] {
                    let old = *cell;
                    for k in 0..9 {
                        cell[k] = old[OPP[k]];
                    }
                } else {
                    let feq = f_eq(rho, ux, uy);
                    for k in 0..9 {
                        cell[k] -= (cell[k] - feq[k]) / tau;
                    }
                }
            });

        // STREAM: each cell pulls from the neighbours its particles came from
        let src = &self.f;
        self.f_next.par_chunks_mut(NX).enumerate().for_each(|(y, row)| {
            for x in 0..NX {
                for k in 0..9 {
                    let sx = (x as i64 - CIX[k] as i64).rem_euclid(NX as i64) as usize;
                    let sy = (y as i64 - CIY[k] as i64).rem_euclid(NY as i64) as usize;
                    row[x][k] = src[sy * NX + sx][k];
                }
            }
        });
        std::mem::swap(&mut self.f, &mut self.f_next);

        // INLET (left column): Zou/He, velocity is prescribed
        for y in 1..(NY - 1) {
            let cell = &mut self.f[y * NX];
            let ux = inlet_profile(y, u0) * ramp;
            let rho = (cell[0] + cell[1] + cell[2] + 2.0 * (cell[3] + cell[4] + cell[5])) / (1.0 - ux);
            let feq = f_eq(rho, ux, 0.0);
            for k in [6, 7, 8] {
                cell[k] = feq[k] + cell[OPP[k]] - feq[OPP[k]];
            }
        }

        // OUTLET (right column): copy the incoming populations from the column next door
        for y in 1..(NY - 1) {
            let inner = self.f[y * NX + (NX - 2)];
            let cell = &mut self.f[y * NX + (NX - 1)];
            for k in [3, 4, 5] {
                cell[k] = inner[k];
            }
        }
    }
}

fn inlet_profile(y: usize, u0: f64) -> f64 {
    let h = (NY - 2) as f64;
    let s = y as f64 - 0.5;
    let base = 4.0 * u0 * s * (h - s) / (h * h);
    base * (1.0 + 0.01 * (2.0 * std::f64::consts::PI * s / h).sin())
}

fn reds(t: f32) -> Color {
    let stops = [
        (1.00, 0.96, 0.94),
        (0.99, 0.73, 0.63),
        (0.98, 0.42, 0.29),
        (0.80, 0.09, 0.11),
        (0.40, 0.00, 0.05),
    ];
    let pos = t.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
    let i = (pos as usize).min(stops.len() - 2);
    let frac = pos - i as f32;
    let (r0, g0, b0) = stops[i];
    let (r1, g1, b1) = stops[i + 1];
    Color::new(r0 + (r1 - r0) * frac, g0 + (g1 - g0) * frac, b0 + (b1 - b0) * frac, 1.0)
}

fn f_eq(rho: f64, ux: f64, uy: f64) -> [f64; 9] {
    let cs2 = 1.0 / 3.0;
    let u_sq = ux * ux + uy * uy;
    let mut feq = [0.0; 9];
    for i in 0..9 {
        let cu = CIX[i] * ux + CIY[i] * uy;
        feq[i] = rho * WI[i] * (1.0 + cu / cs2 + (cu * cu) / (2.0 * cs2 * cs2) - u_sq / (2.0 * cs2));
    }
    feq
}

fn dark_skin() -> Skin {
    let bg = Color::new(0.07, 0.07, 0.09, 1.0);
    let panel = Color::new(0.11, 0.11, 0.14, 1.0);
    let raised = Color::new(0.18, 0.18, 0.22, 1.0);
    let accent = Color::new(0.80, 0.09, 0.11, 1.0);
    let accent_hover = Color::new(0.95, 0.30, 0.25, 1.0);
    let text = Color::new(0.88, 0.88, 0.92, 1.0);

    let ui = root_ui();

    let group_style = ui.style_builder().color(bg).color_hovered(bg).color_clicked(bg).build();
    let window_style = ui.style_builder().color(panel).build();
    let label_style = ui
        .style_builder()
        .text_color(text)
        .font_size(18)
        .margin(RectOffset::new(6.0, 6.0, 4.0, 4.0))
        .build();
    let button_style = ui
        .style_builder()
        .color(raised)
        .color_hovered(accent)
        .color_clicked(accent_hover)
        .text_color(text)
        .font_size(18)
        .margin(RectOffset::new(8.0, 8.0, 6.0, 6.0))
        .build();
    let editbox_style = ui
        .style_builder()
        .color(raised)
        .text_color(text)
        .font_size(16)
        .build();

    Skin {
        group_style,
        window_style,
        label_style,
        button_style,
        editbox_style,
        ..ui.default_skin()
    }
}