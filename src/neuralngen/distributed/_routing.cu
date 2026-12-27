// Hourly finite-volume integration on a single, fixed drainage graph.
// See SaintVenant._step for the PyTorch reference. No fast math or atomics.
// One cooperative grid owns the CFL clock, including retries.
#include <cooperative_groups.h>

constexpr double g = 9.80665;
constexpr double courant = 0.4;
constexpr double dry = 1.e-9;
constexpr double tiny = 1.e-24;

struct Geometry {
    double dx, width, distance, drop, roughness, fraction, share, wave_dx;
    double bank, top, bank_area, bank_run, bank_perimeter, full_width;
    double overbank_width, overbank_n;
};

struct Links {
    int next, prev, reach, first, stop, internal, last;
};

struct Mesh {
    int cells, reaches;
    const Geometry *geo;
    const Links *link;
    const int *upstream;
    double *rates;
};

// During training keep only hour boundaries. Replaying a single hour in
// backward fills this per-step tape up to the measured substep count.
struct Step {
    double h, u, area, half, forward, reverse, drain, scale;
    double flux, remaining, updated, right, incoming, momentum, trial;
};

#define TID (blockIdx.x * blockDim.x + threadIdx.x)
#define FOR_CELLS for (int i = TID; i < mesh.cells; i += blockDim.x * gridDim.x)
#define FOR_UPSTREAM(k) for (int k = edge.first; k < edge.stop; ++k)
#define DEVICE __device__ __forceinline__

DEVICE void sync_grid() {
    if (gridDim.x == 1) __syncthreads();
    else cooperative_groups::this_grid().sync();
}

DEVICE double area(const Geometry &c, double h) {
    if (!c.bank) return c.width * h;
    return h <= c.bank ? h * (c.width + c.bank_run * h)
                       : c.bank_area + (h - c.bank) * c.full_width;
}

DEVICE double depth(const Geometry &c, double a) {
    if (!c.bank) return a / c.width;
    if (a > c.bank_area) return c.bank + (a - c.bank_area) / c.full_width;
    return 2 * a / (c.width + sqrt(c.width * c.width + 4 * c.bank_run * a));
}

// Return the Manning factor and its depth derivative. Branches match
// torch.minimum (split ties) and clamp_min (include equality).
struct Drag { double value, derivative; };

DEVICE Drag drag(const Geometry &c, double h) {
    if (!c.bank) {
        const double p = c.width + 2 * h;
        const double r = c.width * h / p;
        const double f = c.roughness * c.roughness / pow(fmax(r, dry), 4.0 / 3);
        const double dr = c.width * c.width / (p * p);
        return {f, r >= dry ? -(4.0 / 3) * f * dr / r : 0.0};
    }
    const double b = fmin(h, c.bank), a = fmax(h - c.bank, 0.0);
    const double db = h < c.bank ? 1.0 : (h == c.bank ? 0.5 : 0.0);
    const double da = h >= c.bank ? 1.0 : 0.0;
    const double main = b * (c.width + c.bank_run * b) + c.top * a;
    const double dm = db * (c.width + 2 * c.bank_run * b) + c.top * da;
    const double w = c.overbank_width;
    const double pm = c.width + c.bank_perimeter * b + (w == 0 ? 2 * a : 0);
    const double dpm = c.bank_perimeter * db + (w == 0 ? 2 * da : 0);
    const double rm = fmax(main / pm, dry);
    const double drm = main / pm >= dry ? (dm - rm * dpm) / pm : 0;
    const double cm = pow(rm, 2.0 / 3);
    double k = main * cm / c.roughness;
    double dk = cm * (dm + (2.0 / 3) * main * drm / rm) / c.roughness;

    // Below bankfull, floodplain area and its derivative are both zero.
    // At bankfull the reference clamp includes the right-hand derivative.
    const double flood = w * a, df = w * da;
    if (h >= c.bank && w > 0) {
        const double pf = fmax(w + 2 * a, dry);
        const double rf = fmax(flood / pf, dry);
        const double drf = flood / pf >= dry ? (df - rf * 2 * da) / pf : 0;
        const double cf = pow(rf, 2.0 / 3);
        k += flood * cf / c.overbank_n;
        dk += cf * (df + (2.0 / 3) * flood * drf / rf) / c.overbank_n;
    }
    const double inv = (main + flood) / fmax(k, tiny);
    const double dinv = (dm + df - (k >= tiny ? inv * dk : 0)) / fmax(k, tiny);
    return {inv * inv, 2 * inv * dinv};
}

DEVICE double positive(double x) { return fmax(x, 0.0); }
DEVICE double source(const Mesh &mesh, const double *x, int i) {
    return x[mesh.link[i].reach] * mesh.geo[i].fraction;
}

// Warp reduction followed by a second reduction over the warp maxima.
// The kernel always launches a multiple of 32 threads.
DEVICE double warp_max(double x) {
    for (int offset = 16; offset; offset /= 2)
        x = fmax(x, __shfl_down_sync(0xffffffff, x, offset));
    return x;
}

DEVICE double wave_rate(const Mesh &mesh, const Step *s) {
    __shared__ double maxima[32];
    double rate = 0;
    FOR_CELLS {
        const double h = s[i].h, u = s[i].u;
        const double hj = s[mesh.link[i].next].h;
        const double r = (fabs(u) + sqrt(g * fmax(h, hj))) / mesh.geo[i].wave_dx;
        if (!isfinite(r) || !isfinite(h) || h < 0) rate = __longlong_as_double(0x7ff0000000000000LL);
        rate = fmax(rate, r);
    }
    rate = warp_max(rate);
    if (!(threadIdx.x % 32)) maxima[threadIdx.x / 32] = rate;
    __syncthreads();
    const int lane = threadIdx.x % 32;
    rate = warp_max(lane < blockDim.x / 32 ? maxima[lane] : 0.0);
    rate = __shfl_sync(0xffffffff, rate, 0);
    if (gridDim.x > 1) {
        if (!threadIdx.x) mesh.rates[blockIdx.x] = rate;
        sync_grid();
        for (int b = lane; b < gridDim.x; b += 32) rate = fmax(rate, mesh.rates[b]);
        rate = __shfl_sync(0xffffffff, warp_max(rate), 0);
    }
    sync_grid();
    return rate;
}

DEVICE void step(const Mesh &mesh, Step *s, Step *out, const double *x, double dt) {
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const double dl = s[i].area - s[edge.prev].area;
        const double dr = edge.internal ? s[edge.next].area - s[i].area : 0;
        const double product = dl * dr;
        s[i].half = product > 0 ? product / (dl + dr) : 0;
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const Geometry &c = mesh.geo[i];
        Step &v = s[i];
        const Step &j = s[edge.next];
        const double f = positive(1 - fabs(v.u) * dt / c.dx);
        const double left = v.area + f * v.half;
        // A negative donor depth is evaluated in the current face's section.
        const double right = area(c, j.h) - (edge.internal ? f * j.half : 0);
        v.forward = positive(v.u) * left;
        v.reverse = positive(-v.u) * right;
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        double reverse = 0;
        FOR_UPSTREAM(k) { reverse += s[mesh.upstream[k]].reverse; }
        Step &v = s[i];
        v.drain = v.forward + reverse;
        v.scale = fmin(v.area * mesh.geo[i].dx / fmax(dt * v.drain, tiny), 1.0);
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        Step &v = s[i];
        double arriving = 0, leaving = 0;
        FOR_UPSTREAM(k) {
            const Step &a = s[mesh.upstream[k]];
            arriving += a.forward * a.scale;
            leaving += a.reverse * v.scale;
        }
        const double fwd = v.forward * v.scale;
        const double rev = v.reverse * s[edge.next].scale;
        v.flux = fwd - rev;
        const double volume = v.area * mesh.geo[i].dx;
        v.remaining = volume - dt * (fwd + leaving);
        v.updated = positive(v.remaining)
                  + dt * (arriving + rev + source(mesh, x, i));
        out[i].h = depth(mesh.geo[i], v.updated / mesh.geo[i].dx);
        // Store area with the new depth before the existing grid barrier.
        // This also covers a CFL retry and the next step's limiter stencil.
        out[i].area = area(mesh.geo[i], out[i].h);
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const Links &down = mesh.link[edge.next];
        double rate = 0;
        for (int k = down.first; k < down.stop; ++k)
            rate += s[mesh.upstream[k]].flux;
        s[i].right = s[i].flux + 0.5 * mesh.geo[i].share * (s[edge.next].flux - rate);
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const Geometry &c = mesh.geo[i];
        Step &v = s[i];
        const int j = edge.next;
        double pos = 0, momentum = 0;
        FOR_UPSTREAM(k) {
            const Step &a = s[mesh.upstream[k]];
            pos += positive(a.right);
            momentum += positive(a.right) * a.u;
        }
        const double neg = positive(-v.right);
        const double supply = 0.5 * (source(mesh, x, i) + c.share * source(mesh, x, j));
        const double headwater = edge.first == edge.stop ? 0.5 * v.forward * v.scale : 0;
        v.incoming = pos + neg + supply + headwater;
        v.momentum = momentum + neg * s[j].u;
        const double dual = 0.5 * (v.updated + c.share * s[j].updated) / dt;
        const double mixed = v.u + (v.momentum - v.incoming * v.u)
                           / fmax(fmax(dual, v.incoming), tiny);
        const double slope = c.drop + (i == j ? 0 : out[i].h - out[j].h);
        v.trial = mixed + dt * g * slope / c.distance;
        const double trial = i == j ? positive(v.trial) : v.trial;
        const double donor = trial >= 0 ? out[i].h : out[j].h;
        const double friction = dt * g * drag(c, donor).value;
        const double root = sqrt(1 + 4 * friction * fabs(trial));
        out[i].u = donor <= dry ? 0 : 2 * trial / (1 + root);
    }
    sync_grid();
}

// An adjoint is the partial derivative of the final objective with respect
// to a scalar in step(). Gather along reversed edges in a fixed order to
// avoid unordered floating-point atomics at confluences.
struct Adjoint {
    double h, u, source, down_h, incoming, momentum, dual;
    double right, updated, forward, reverse, drain, area;
    double left_half, right_half, dl, dr;
};

// Python allocates each structure as a packed row of scalars.
static_assert(sizeof(Geometry) == 16 * sizeof(double), "geometry layout");
static_assert(sizeof(Links) == 7 * sizeof(int), "topology layout");
static_assert(sizeof(Step) == 15 * sizeof(double), "forward tape layout");
static_assert(sizeof(Adjoint) == 17 * sizeof(double), "adjoint layout");

DEVICE double top_width(const Geometry &c, double h) {
    if (!c.bank) return c.width;
    return h <= c.bank ? c.width + 2 * c.bank_run * h : c.full_width;
}

// The reference splits a signed value as (abs(x) ± x) / 2.
DEVICE double positive_grad(double x) {
    return x > 0 ? 1 : (x < 0 ? 0 : 0.5);
}

DEVICE void reverse_step(const Mesh &mesh, const Step *s, const Step *out,
                         Adjoint *bar, const double *dq, double dt, double seconds) {
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const Geometry &c = mesh.geo[i];
        const Step &v = s[i];
        Adjoint &a = bar[i];
        const int j = edge.next;
        // Implicit differentiation of u + friction * u * |u| = trial.
        const double donor = v.trial >= 0 ? out[i].h : out[j].h;
        const double speed = out[i].u;
        double dtrial = 0, ddonor = 0;
        if (donor > dry && !(i == j && v.trial < 0)) {
            const Drag friction = drag(c, donor);
            dtrial = a.u / (1 + 2 * dt * g * friction.value * fabs(speed));
            ddonor = -dtrial * speed * fabs(speed) * dt * g * friction.derivative;
        }
        const double slope = i == j ? 0 : dtrial * dt * g / c.distance;
        a.h += slope + (v.trial >= 0 ? ddonor : 0);
        a.down_h = -slope + (v.trial < 0 ? ddonor : 0);

        const double dual = 0.5 * (v.updated + c.share * s[j].updated) / dt;
        const double den = fmax(dual, v.incoming);
        const double part = positive_grad(dual - v.incoming);
        a.momentum = dtrial / fmax(den, tiny);
        const double dden = den >= tiny ?
            -a.momentum * (v.momentum - v.incoming * v.u) / den : 0;
        a.dual = dden * part * 0.5 / dt;
        a.incoming = dden * (1 - part) - v.u * a.momentum;
        a.u = dtrial - v.incoming * a.momentum;
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const Geometry &c = mesh.geo[i];
        const Step &v = s[i];
        Adjoint &a = bar[i];
        const int j = edge.next;
        double dh = a.h, dual = a.dual, supply = 0.5 * a.incoming;
        FOR_UPSTREAM(k) {
            const int r = mesh.upstream[k];
            const Adjoint &up = bar[r];
            dh += up.down_h;
            dual += mesh.geo[r].share * up.dual;
            supply += 0.5 * mesh.geo[r].share * up.incoming;
            a.u += positive(-s[r].right) * up.momentum;
        }
        double width = c.width;
        if (c.bank) {
            const double area_new = v.updated / c.dx;
            width = area_new <= c.bank_area ?
                sqrt(c.width * c.width + 4 * c.bank_run * area_new) : c.full_width;
        }
        a.updated = dual + dh / width / c.dx;
        a.source += dt * a.updated + supply;
        const double pos = i == j ? 0 : bar[j].incoming + v.u * bar[j].momentum;
        const double neg = a.incoming + s[j].u * a.momentum;
        a.right = positive_grad(v.right) * pos - positive_grad(-v.right) * neg;
        if (i != j) a.u += positive(v.right) * bar[j].momentum;
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const int j = edge.next;
        const Links &down = mesh.link[j];
        Adjoint &a = bar[i];
        double flux = a.right;
        if (edge.last) flux += dt * (dq[edge.reach] / seconds);
        FOR_UPSTREAM(k) {
            const int r = mesh.upstream[k];
            flux += 0.5 * mesh.geo[r].share * bar[r].right;
        }
        if (i != j) {
            for (int k = down.first; k < down.stop; ++k) {
                const int r = mesh.upstream[k];
                flux -= 0.5 * mesh.geo[r].share * bar[r].right;
            }
        }
        const double head = edge.first == edge.stop ? 0.5 * a.incoming : 0;
        a.forward = flux + head - (s[i].remaining >= 0 ? dt * a.updated : 0)
                  + (i != j ? dt * bar[j].updated : 0);
        a.reverse = -flux + dt * a.updated
                  - (i != j && s[j].remaining >= 0 ? dt * bar[j].updated : 0);
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const Step &v = s[i];
        Adjoint &a = bar[i];
        const double dx = mesh.geo[i].dx;
        const double den = fmax(dt * v.drain, tiny);
        double dscale = 0;
        if (v.area * dx / den <= 1) {
            dscale = a.forward * v.forward;
            FOR_UPSTREAM(k) {
                const int r = mesh.upstream[k];
                dscale += bar[r].reverse * s[r].reverse;
            }
        }
        a.drain = dt * v.drain >= tiny ? -dt * dscale * v.scale / den : 0;
        a.area = dx * (dscale / den + (v.remaining >= 0 ? a.updated : 0));
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        const Geometry &c = mesh.geo[i];
        const Step &v = s[i];
        Adjoint &a = bar[i];
        const int j = edge.next;
        const double f = 1 - fabs(v.u) * dt / c.dx;
        const double lh = v.half, rh = edge.internal ? s[j].half : 0;
        const double df = a.forward * v.scale + a.drain;
        const double dr = a.reverse * s[j].scale + (i != j ? bar[j].drain : 0);
        const double left = df * positive(v.u), right = dr * positive(-v.u);
        a.u += df * positive_grad(v.u) * (v.area + positive(f) * lh)
             - dr * positive_grad(-v.u) * (area(c, s[j].h) - positive(f) * rh);
        if (f >= 0 && v.u != 0)
            a.u -= (left * lh - right * rh) * copysign(dt / c.dx, v.u);
        a.area += left;
        a.down_h = right * top_width(c, s[j].h);
        a.left_half = left * positive(f);
        a.right_half = right * positive(f);
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        Adjoint &a = bar[i];
        const double dl = s[i].area - s[edge.prev].area;
        const double dr = edge.internal ? s[edge.next].area - s[i].area : 0;
        a.dl = a.dr = 0;
        if (dl * dr > 0) {
            const double dhalf = a.left_half - bar[edge.prev].right_half;
            const double den = dl + dr;
            a.dl = dhalf * (dr / den) * (dr / den);
            a.dr = dhalf * (dl / den) * (dl / den);
        }
    }
    sync_grid();
    FOR_CELLS {
        const Links &edge = mesh.link[i];
        Adjoint &a = bar[i];
        double da = a.area + a.dl - a.dr;
        if (edge.prev != i) da += bar[edge.prev].dr;
        if (edge.internal) da -= bar[edge.next].dl;
        a.h = da * top_width(mesh.geo[i], s[i].h);
        if (edge.next == i) a.h += a.down_h;
        FOR_UPSTREAM(k) { a.h += bar[mesh.upstream[k]].down_h; }
    }
    sync_grid();
}

// All threads take the same time step. Record a status for every interval.
// A failed replay is an error, even if the new sequence would satisfy CFL.
extern "C" __global__ void route(
    int cells, int reaches, int hours, double seconds, double proposal_factor,
    int capacity,
    const Geometry *geo, const Links *links, const int *upstream,
    const double *x, double *state, double *q, int *steps,
    Step *tape, Adjoint *bar, double *dts, double *dstate, double *dx, double *rates)
{
    const Mesh mesh = {cells, reaches, geo, links, upstream, rates};
    const bool backward = bar != nullptr;
    // Forward and adjoint replay use the same initial proposal. The acceptance
    // bound and retry rule below still use the full Courant limit.
    const double target = proposal_factor * courant;
    FOR_CELLS {
        if (backward) {
            bar[i].h = dstate[2 * hours * cells + i];
            bar[i].u = dstate[(2 * hours + 1) * cells + i];
        }
    }
    for (int hour = 0; hour < hours; ++hour) {
        const int t = backward ? hours - 1 - hour : hour;
        // All threads read the count before a replay can report an error.
        const int expected = backward ? steps[t] : 0;
        double *boundary = state + 2 * t * cells;
        double *transport = q + t * reaches;
        const double *lateral = x + t * reaches;
        FOR_CELLS {
            tape[i].h = boundary[i];
            tape[i].area = area(geo[i], boundary[i]);
            tape[i].u = boundary[cells + i];
            if (backward) bar[i].source = 0;
        }
        sync_grid();
        Step *s = tape;
        double elapsed = 0, rate = wave_rate(mesh, s);
        int count = 0;
        while (elapsed < seconds) {
            if (count >= 100000 || (backward && count >= capacity)) {
                if (TID == 0) steps[t] = -1;
                return;
            }
            Step *out = backward ? s + cells : (s == tape ? tape + cells : tape);
            double dt = fmin(fmin(120., seconds - elapsed), target / fmax(rate, 1.e-12));
            for (int trial = 0; ; ++trial) {
                if (dt <= 0 || trial >= 24) {
                    if (TID == 0) steps[t] = -2;
                    return;
                }
                step(mesh, s, out, lateral, dt);
                rate = wave_rate(mesh, out);
                if (!isfinite(rate)) {
                    if (TID == 0) steps[t] = -3;
                    return;
                }
                if (rate * dt <= courant * (1 + 1.e-10)) break;
                dt = 0.95 * courant / rate;
            }
            if (backward) {
                if (TID == 0) dts[count] = dt;
            } else {
                FOR_CELLS {
                    if (links[i].last)
                        transport[links[i].reach] += dt * s[i].flux;
                }
            }
            s = out;
            elapsed += dt;
            ++count;
        }
        sync_grid();
        if (!backward) {
            if (TID == 0) steps[t] = count;
            FOR_CELLS {
                boundary[2 * cells + i] = s[i].h;
                boundary[3 * cells + i] = s[i].u;
                if (links[i].last) transport[links[i].reach] /= seconds;
            }
        } else {
            if (count != expected) {
                if (TID == 0) steps[t] = -4;
                return;
            }
            for (int k = count - 1; k >= 0; --k) {
                reverse_step(mesh, s - cells, s, bar, transport, dts[k], seconds);
                s -= cells;
            }
            FOR_CELLS {
                if (links[i].last) {
                    double total = 0;
                    for (int k = i; k >= 0 && links[k].reach == links[i].reach; --k)
                        total += bar[k].source * geo[k].fraction;
                    dx[t * reaches + links[i].reach] = total;
                }
                bar[i].h += dstate[2 * t * cells + i];
                bar[i].u += dstate[(2 * t + 1) * cells + i];
                if (!t) {
                    dstate[i] = bar[i].h;
                    dstate[cells + i] = bar[i].u;
                }
            }
        }
        sync_grid();
    }
}
