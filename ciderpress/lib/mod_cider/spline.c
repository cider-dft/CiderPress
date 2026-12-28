// CiderPress: Machine-learning based density functional theory calculations
// Copyright (C) 2024 The President and Fellows of Harvard College
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>
//
// Author: Kyle Bystrom <kylebystrom@gmail.com>
//

#include "spline.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#define MIN(X, Y) ((X) < (Y) ? (X) : (Y))
#define MAX(X, Y) ((X) > (Y) ? (X) : (Y))

/* Polynomial coefficients for cubic splines
 * Following convention from the EconForge interpolation
 * module, the order is t^3, t^2, t^1, t^0.
 */
double _SPLINE_W0[16] = {-1.0 / 6.0, 1.0 / 2.0, -1.0 / 2.0, 1.0 / 6.0,
                         1.0 / 2.0,  -1.0,      0.0,        2.0 / 3.0,
                         -1.0 / 2.0, 1.0 / 2.0, 1.0 / 2.0,  1.0 / 6.0,
                         1.0 / 6.0,  0.0,       0.0,        0.0};

/* Polynomial coefficients for derivative of cubic spline. */
double _SPLINE_W1[16] = {0.0,  -1.0 / 2.0, 1.0, -1.0 / 2.0, 0.0, 3.0 / 2.0,
                         -2.0, 0.0,        0.0, -3.0 / 2.0, 1.0, 1.0 / 2.0,
                         0.0,  1.0 / 2.0,  0.0, 0.0};

/* Polynomial coefficients for second derivative of cubic spline. */
double _SPLINE_W2[16] = {0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 3.0, -2.0,
                         0.0, 0.0, -3.0, 1.0, 0.0, 0.0, 1.0, 0.0};

#define SPLINEW0(a, b) _SPLINE_W0[4 * a + b]
#define SPLINEW1(a, b) _SPLINE_W1[4 * a + b]
#define SPLINEW2(a, b) _SPLINE_W2[4 * a + b]

void get_cubic_spline_coeff(double *x, double *y, double *spline, int N) {
    double **coeff = (double **)malloc(3 * sizeof(double *));
    coeff[0] = spline + 2 * N;
    coeff[1] = spline + 3 * N;
    coeff[2] = spline + 4 * N;

    int i;
    for (i = 0; i < N; i++) {
        spline[i] = x[i];
        spline[N + i] = y[i];
    }

    double d1p1 = (y[1] - y[0]) / (x[1] - x[0]);
    if (d1p1 > 0.99E30) {
        coeff[1][0] = 0;
        coeff[0][0] = 0;
    } else {
        coeff[1][0] = -0.5;
        coeff[0][0] =
            (3 / (x[1] - x[0])) * ((y[1] - y[0]) / (x[1] - x[0]) - d1p1);
    }

    double s = 0, r = 0;

    for (i = 1; i < N - 1; i++) {
        s = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1]);
        r = s * coeff[1][i - 1] + 2;
        coeff[1][i] = (s - 1) / r;
        coeff[0][i] = (6 *
                           ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) -
                            (y[i] - y[i - 1]) / (x[i] - x[i - 1])) /
                           (x[i + 1] - x[i - 1]) -
                       s * coeff[0][i - 1]) /
                      r;
    }

    coeff[0][N - 1] = 0;
    coeff[1][N - 1] = 0;
    coeff[2][N - 1] = 0;

    for (i = N - 2; i >= 0; i--) {
        coeff[1][i] = coeff[1][i] * coeff[1][i + 1] + coeff[0][i];
    }

    for (i = 0; i < N - 1; i++) {
        s = x[i + 1] - x[i];
        r = (coeff[1][i + 1] - coeff[1][i]) / 6;
        coeff[2][i] = r / s;
        coeff[1][i] = coeff[1][i] / 2;
        coeff[0][i] = (y[i + 1] - y[i]) / s - (coeff[1][i] + r) * s;
    }

    free(coeff);
}

double spline_integral(double *spline, int N) {
    double *x = spline;
    double *a = spline + N;
    double *b = spline + 2 * N;
    double *c = spline + 3 * N;
    double *d = spline + 4 * N;
    double dx = 0;
    double integral = 0;
    int i;
    for (i = 0; i < N - 1; i++) {
        dx = x[i + 1] - x[i];
        integral +=
            dx * (a[i] + dx * (b[i] / 2 + dx * (c[i] / 3 + d[i] * dx / 4)));
    }

    return integral;
}

#define NPHI(IND) nmask *(SPLINEW1(IND, 3) * t1 + SPLINEW0(IND, 3))
#define PPHI(IND)                                                              \
    pmask *                                                                    \
        ((3 * SPLINEW0(IND, 0) + 2 * SPLINEW0(IND, 1) + SPLINEW0(IND, 2)) *    \
             (t1 - 1) +                                                        \
         (SPLINEW0(IND, 0) + SPLINEW0(IND, 1) + SPLINEW0(IND, 2) +             \
          SPLINEW0(IND, 3)));
#define IPHI(IND)                                                              \
    imask *(SPLINEW0(IND, 0) * t3 + SPLINEW0(IND, 1) * t2 +                    \
            SPLINEW0(IND, 2) * t1 + SPLINEW0(IND, 3) * t0)

#define D_NPHI(IND) nmask *SPLINEW1(IND, 3)
#define D_PPHI(IND)                                                            \
    pmask * (3 * SPLINEW0(IND, 0) + 2 * SPLINEW0(IND, 1) + SPLINEW0(IND, 2))
#define D_IPHI(IND)                                                            \
    imask *(SPLINEW1(IND, 1) * t2 + SPLINEW1(IND, 2) * t1 +                    \
            SPLINEW1(IND, 3) * t0)

#define SPLINE_PARAM_1D(invar, nvar, x0var, dinvvar)                           \
    u0 = (invar[index] - x0var) * dinvvar;                                     \
    i0 = MAX(MIN((int)floor(u0), nvar - 2), 0);                                \
    t1 = u0 - i0;                                                              \
    t2 = t1 * t1;                                                              \
    t3 = t2 * t1;                                                              \
    nmask = t1 < 0;                                                            \
    pmask = t1 > 1;                                                            \
    imask = !(nmask || pmask);

void eval_1d_spline_0(const double *in, double *out, const double x0,
                      const double x1, const int n, const double *c,
                      const size_t nsamples) {
    const double dinv = (n - 1) / (x1 - x0);
    int i0;
    double u0, t1, t2, t3;
    double phi0, phi1, phi2, phi3;
    const double t0 = 1.0;
    int nmask, pmask, imask;
    for (size_t index = 0; index < nsamples; index++) {
        SPLINE_PARAM_1D(in, n, x0, dinv);
        phi0 = NPHI(0) + IPHI(0) + PPHI(0);
        phi1 = NPHI(1) + IPHI(1) + PPHI(1);
        phi2 = NPHI(2) + IPHI(2) + PPHI(2);
        phi3 = NPHI(3) + IPHI(3) + PPHI(3);
        out[index] = phi0 * c[i0 + 0] + phi1 * c[i0 + 1] + phi2 * c[i0 + 2] +
                     phi3 * c[i0 + 3];
    }
}

void eval_1d_spline_01(const double *in, double *out, double *dout,
                       const double x0, const double x1, const int n,
                       const double *c, const size_t nsamples) {
#pragma omp parallel
    {
        const double dinv = (n - 1) / (x1 - x0);
        int i0;
        double u0, t1, t2, t3;
        double phi0, phi1, phi2, phi3;
        const double t0 = 1.0;
        int nmask, pmask, imask;
#pragma omp for schedule(static)
        for (size_t index = 0; index < nsamples; index++) {
            SPLINE_PARAM_1D(in, n, x0, dinv);
            phi0 = NPHI(0) + IPHI(0) + PPHI(0);
            phi1 = NPHI(1) + IPHI(1) + PPHI(1);
            phi2 = NPHI(2) + IPHI(2) + PPHI(2);
            phi3 = NPHI(3) + IPHI(3) + PPHI(3);
            out[index] = phi0 * c[i0 + 0] + phi1 * c[i0 + 1] +
                         phi2 * c[i0 + 2] + phi3 * c[i0 + 3];
            phi0 = D_NPHI(0) + D_IPHI(0) + D_PPHI(0);
            phi1 = D_NPHI(1) + D_IPHI(1) + D_PPHI(1);
            phi2 = D_NPHI(2) + D_IPHI(2) + D_PPHI(2);
            phi3 = D_NPHI(3) + D_IPHI(3) + D_PPHI(3);
            dout[index] = dinv * (phi0 * c[i0 + 0] + phi1 * c[i0 + 1] +
                                  phi2 * c[i0 + 2] + phi3 * c[i0 + 3]);
        }
    }
}

void eval_2d_spline_0(const double *inx, const double *iny, double *out,
                      const double x0, const double x1, const int nx,
                      const double y0, const double y1, const int ny,
                      const double *c, const size_t nsamples) {
#pragma omp parallel
    {
        const double dinvx = (nx - 1) / (x1 - x0);
        const double dinvy = (ny - 1) / (y1 - y0);
        int i0;
        double u0, t1, t2, t3;
        double phi0x, phi1x, phi2x, phi3x;
        double phi0y, phi1y, phi2y, phi3y;
        const double t0 = 1.0;
        const double *cy;
        const int nyp2 = ny + 2;
        int nmask, pmask, imask;
#pragma omp for schedule(static)
        for (size_t index = 0; index < nsamples; index++) {
            SPLINE_PARAM_1D(inx, nx, x0, dinvx);
            phi0x = NPHI(0) + IPHI(0) + PPHI(0);
            phi1x = NPHI(1) + IPHI(1) + PPHI(1);
            phi2x = NPHI(2) + IPHI(2) + PPHI(2);
            phi3x = NPHI(3) + IPHI(3) + PPHI(3);
            cy = c + (size_t)i0 * nyp2;

            SPLINE_PARAM_1D(iny, ny, y0, dinvy);
            phi0y = NPHI(0) + IPHI(0) + PPHI(0);
            phi1y = NPHI(1) + IPHI(1) + PPHI(1);
            phi2y = NPHI(2) + IPHI(2) + PPHI(2);
            phi3y = NPHI(3) + IPHI(3) + PPHI(3);

            out[index] = phi0x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                  phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            cy = cy + nyp2;
            out[index] += phi1x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                   phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            cy = cy + nyp2;
            out[index] += phi2x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                   phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            cy = cy + nyp2;
            out[index] += phi3x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                   phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
        }
    }
}

#define PHITERM(a)                                                             \
    phi0##a *c##a[i0 + 0] + phi1##a *c##a[i0 + 1] + phi2##a *c##a[i0 + 2] +    \
        phi3##a *c##a[i0 + 3]

void eval_2d_spline_01(const double *inx, const double *iny, double *out,
                       double *doutx, double *douty, const double x0,
                       const double x1, const int nx, const double y0,
                       const double y1, const int ny, const double *c,
                       const size_t nsamples) {
#pragma omp parallel
    {
        double dinvx = (nx - 1) / (x1 - x0);
        double dinvy = (ny - 1) / (y1 - y0);
        int i0;
        double u0, t1, t2, t3;
        double phi0x, phi1x, phi2x, phi3x;
        double dphi0x, dphi1x, dphi2x, dphi3x;
        double phi0y, phi1y, phi2y, phi3y;
        double dphi0y, dphi1y, dphi2y, dphi3y;
        const double t0 = 1.0;
        const double *cy;
        const int nyp2 = ny + 2;
        int nmask, pmask, imask;
#pragma omp for schedule(static)
        for (size_t index = 0; index < nsamples; index++) {
            SPLINE_PARAM_1D(inx, nx, x0, dinvx);
            phi0x = NPHI(0) + IPHI(0) + PPHI(0);
            phi1x = NPHI(1) + IPHI(1) + PPHI(1);
            phi2x = NPHI(2) + IPHI(2) + PPHI(2);
            phi3x = NPHI(3) + IPHI(3) + PPHI(3);
            dphi0x = D_NPHI(0) + D_IPHI(0) + D_PPHI(0);
            dphi1x = D_NPHI(1) + D_IPHI(1) + D_PPHI(1);
            dphi2x = D_NPHI(2) + D_IPHI(2) + D_PPHI(2);
            dphi3x = D_NPHI(3) + D_IPHI(3) + D_PPHI(3);
            cy = c + (size_t)i0 * nyp2;

            SPLINE_PARAM_1D(iny, ny, y0, dinvy);
            phi0y = NPHI(0) + IPHI(0) + PPHI(0);
            phi1y = NPHI(1) + IPHI(1) + PPHI(1);
            phi2y = NPHI(2) + IPHI(2) + PPHI(2);
            phi3y = NPHI(3) + IPHI(3) + PPHI(3);
            dphi0y = D_NPHI(0) + D_IPHI(0) + D_PPHI(0);
            dphi1y = D_NPHI(1) + D_IPHI(1) + D_PPHI(1);
            dphi2y = D_NPHI(2) + D_IPHI(2) + D_PPHI(2);
            dphi3y = D_NPHI(3) + D_IPHI(3) + D_PPHI(3);
            if ((ptrdiff_t)(cy + i0 + 3 - c) >= (nx + 2) * (ny + 2)) {
                printf("TOO BIG %d %d %d %p\n", i0, nx, ny,
                       (ptrdiff_t)(cy + i0 + 3 - c));
            }
            if ((ptrdiff_t)cy + i0 - (ptrdiff_t)c < 0) {
                printf("TOO SMALL %d %d %d\n", i0, nx, ny);
            }

            out[index] = phi0x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                  phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            doutx[index] = dphi0x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                     phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            douty[index] = phi0x * (dphi0y * cy[i0 + 0] + dphi1y * cy[i0 + 1] +
                                    dphi2y * cy[i0 + 2] + dphi3y * cy[i0 + 3]);

            cy = cy + nyp2;
            out[index] += phi1x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                   phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            doutx[index] += dphi1x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                      phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            douty[index] += phi1x * (dphi0y * cy[i0 + 0] + dphi1y * cy[i0 + 1] +
                                     dphi2y * cy[i0 + 2] + dphi3y * cy[i0 + 3]);

            cy = cy + nyp2;
            out[index] += phi2x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                   phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            doutx[index] += dphi2x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                      phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            douty[index] += phi2x * (dphi0y * cy[i0 + 0] + dphi1y * cy[i0 + 1] +
                                     dphi2y * cy[i0 + 2] + dphi3y * cy[i0 + 3]);

            cy = cy + nyp2;
            out[index] += phi3x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                   phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            doutx[index] += dphi3x * (phi0y * cy[i0 + 0] + phi1y * cy[i0 + 1] +
                                      phi2y * cy[i0 + 2] + phi3y * cy[i0 + 3]);
            douty[index] += phi3x * (dphi0y * cy[i0 + 0] + dphi1y * cy[i0 + 1] +
                                     dphi2y * cy[i0 + 2] + dphi3y * cy[i0 + 3]);

            doutx[index] *= dinvx;
            douty[index] *= dinvy;
        }
    }
}

#define INCREMENT_SPLINE_3D_0(ix, iy)                                          \
    out[index] += phi##ix##x * phi##iy##y *                                    \
                  (phi0z * cz[i0 + 0] + phi1z * cz[i0 + 1] +                   \
                   phi2z * cz[i0 + 2] + phi3z * cz[i0 + 3]);

#define INCREMENT_SPLINE_3D(ix, iy)                                            \
    out[index] += phi##ix##x * phi##iy##y *                                    \
                  (phi0z * cz[i0 + 0] + phi1z * cz[i0 + 1] +                   \
                   phi2z * cz[i0 + 2] + phi3z * cz[i0 + 3]);                   \
    doutx[index] += dphi##ix##x * phi##iy##y *                                 \
                    (phi0z * cz[i0 + 0] + phi1z * cz[i0 + 1] +                 \
                     phi2z * cz[i0 + 2] + phi3z * cz[i0 + 3]);                 \
    douty[index] += phi##ix##x * dphi##iy##y *                                 \
                    (phi0z * cz[i0 + 0] + phi1z * cz[i0 + 1] +                 \
                     phi2z * cz[i0 + 2] + phi3z * cz[i0 + 3]);                 \
    doutz[index] += phi##ix##x * phi##iy##y *                                  \
                    (dphi0z * cz[i0 + 0] + dphi1z * cz[i0 + 1] +               \
                     dphi2z * cz[i0 + 2] + dphi3z * cz[i0 + 3]);

void eval_3d_spline_0(const double *inx, const double *iny, const double *inz,
                      double *out, const double x0, const double x1,
                      const int nx, const double y0, const double y1,
                      const int ny, const double z0, const double z1,
                      const int nz, const double *c, const size_t nsamples) {
#pragma omp parallel
    {
        const double dinvx = (nx - 1) / (x1 - x0);
        const double dinvy = (ny - 1) / (y1 - y0);
        const double dinvz = (nz - 1) / (z1 - z0);
        int i0;
        double u0, t1, t2, t3;
        double phi0x, phi1x, phi2x, phi3x;
        double phi0y, phi1y, phi2y, phi3y;
        double phi0z, phi1z, phi2z, phi3z;
        const double t0 = 1.0;
        const double *cz;
        const int nyzp2 = (ny + 2) * (nz + 2);
        const int nzp2 = nz + 2;
        int nmask, pmask, imask;
#pragma omp for schedule(static)
        for (size_t index = 0; index < nsamples; index++) {
            SPLINE_PARAM_1D(inx, nx, x0, dinvx);
            phi0x = NPHI(0) + IPHI(0) + PPHI(0);
            phi1x = NPHI(1) + IPHI(1) + PPHI(1);
            phi2x = NPHI(2) + IPHI(2) + PPHI(2);
            phi3x = NPHI(3) + IPHI(3) + PPHI(3);
            cz = c + (size_t)i0 * nyzp2;

            SPLINE_PARAM_1D(iny, ny, y0, dinvy);
            phi0y = NPHI(0) + IPHI(0) + PPHI(0);
            phi1y = NPHI(1) + IPHI(1) + PPHI(1);
            phi2y = NPHI(2) + IPHI(2) + PPHI(2);
            phi3y = NPHI(3) + IPHI(3) + PPHI(3);
            cz = cz + (size_t)i0 * nzp2;

            SPLINE_PARAM_1D(inz, nz, z0, dinvz);
            phi0z = NPHI(0) + IPHI(0) + PPHI(0);
            phi1z = NPHI(1) + IPHI(1) + PPHI(1);
            phi2z = NPHI(2) + IPHI(2) + PPHI(2);
            phi3z = NPHI(3) + IPHI(3) + PPHI(3);

            out[index] = 0;

            INCREMENT_SPLINE_3D_0(0, 0)
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(0, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(0, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(0, 3);
            cz = cz + (size_t)(nyzp2 - 3 * nzp2);
            INCREMENT_SPLINE_3D_0(1, 0);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(1, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(1, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(1, 3);
            cz = cz + (size_t)(nyzp2 - 3 * nzp2);
            INCREMENT_SPLINE_3D_0(2, 0);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(2, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(2, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(2, 3);
            cz = cz + (size_t)(nyzp2 - 3 * nzp2);
            INCREMENT_SPLINE_3D_0(3, 0);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(3, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(3, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D_0(3, 3);
        }
    }
}

void eval_3d_spline_01(const double *inx, const double *iny, const double *inz,
                       double *out, double *doutx, double *douty, double *doutz,
                       const double x0, const double x1, const int nx,
                       const double y0, const double y1, const int ny,
                       const double z0, const double z1, const int nz,
                       const double *c, const size_t nsamples) {
#pragma omp parallel
    {
        const double dinvx = (nx - 1) / (x1 - x0);
        const double dinvy = (ny - 1) / (y1 - y0);
        const double dinvz = (nz - 1) / (z1 - z0);
        int i0;
        double u0, t1, t2, t3;
        double phi0x, phi1x, phi2x, phi3x;
        double dphi0x, dphi1x, dphi2x, dphi3x;
        double phi0y, phi1y, phi2y, phi3y;
        double dphi0y, dphi1y, dphi2y, dphi3y;
        double phi0z, phi1z, phi2z, phi3z;
        double dphi0z, dphi1z, dphi2z, dphi3z;
        const double t0 = 1.0;
        const double *cz;
        const int nyzp2 = (ny + 2) * (nz + 2);
        const int nzp2 = nz + 2;
        int nmask, pmask, imask;
#pragma omp for schedule(static)
        for (size_t index = 0; index < nsamples; index++) {
            SPLINE_PARAM_1D(inx, nx, x0, dinvx);
            phi0x = NPHI(0) + IPHI(0) + PPHI(0);
            phi1x = NPHI(1) + IPHI(1) + PPHI(1);
            phi2x = NPHI(2) + IPHI(2) + PPHI(2);
            phi3x = NPHI(3) + IPHI(3) + PPHI(3);
            dphi0x = D_NPHI(0) + D_IPHI(0) + D_PPHI(0);
            dphi1x = D_NPHI(1) + D_IPHI(1) + D_PPHI(1);
            dphi2x = D_NPHI(2) + D_IPHI(2) + D_PPHI(2);
            dphi3x = D_NPHI(3) + D_IPHI(3) + D_PPHI(3);
            cz = c + (size_t)i0 * nyzp2;

            SPLINE_PARAM_1D(iny, ny, y0, dinvy);
            phi0y = NPHI(0) + IPHI(0) + PPHI(0);
            phi1y = NPHI(1) + IPHI(1) + PPHI(1);
            phi2y = NPHI(2) + IPHI(2) + PPHI(2);
            phi3y = NPHI(3) + IPHI(3) + PPHI(3);
            dphi0y = D_NPHI(0) + D_IPHI(0) + D_PPHI(0);
            dphi1y = D_NPHI(1) + D_IPHI(1) + D_PPHI(1);
            dphi2y = D_NPHI(2) + D_IPHI(2) + D_PPHI(2);
            dphi3y = D_NPHI(3) + D_IPHI(3) + D_PPHI(3);
            cz = cz + (size_t)i0 * nzp2;

            SPLINE_PARAM_1D(inz, nz, z0, dinvz);
            phi0z = NPHI(0) + IPHI(0) + PPHI(0);
            phi1z = NPHI(1) + IPHI(1) + PPHI(1);
            phi2z = NPHI(2) + IPHI(2) + PPHI(2);
            phi3z = NPHI(3) + IPHI(3) + PPHI(3);
            dphi0z = D_NPHI(0) + D_IPHI(0) + D_PPHI(0);
            dphi1z = D_NPHI(1) + D_IPHI(1) + D_PPHI(1);
            dphi2z = D_NPHI(2) + D_IPHI(2) + D_PPHI(2);
            dphi3z = D_NPHI(3) + D_IPHI(3) + D_PPHI(3);

            out[index] = 0;
            doutx[index] = 0;
            douty[index] = 0;
            doutz[index] = 0;

            INCREMENT_SPLINE_3D(0, 0);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(0, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(0, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(0, 3);
            cz = cz + (size_t)(nyzp2 - 3 * nzp2);
            INCREMENT_SPLINE_3D(1, 0);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(1, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(1, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(1, 3);
            cz = cz + (size_t)(nyzp2 - 3 * nzp2);
            INCREMENT_SPLINE_3D(2, 0);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(2, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(2, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(2, 3);
            cz = cz + (size_t)(nyzp2 - 3 * nzp2);
            INCREMENT_SPLINE_3D(3, 0);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(3, 1);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(3, 2);
            cz = cz + nzp2;
            INCREMENT_SPLINE_3D(3, 3);

            doutx[index] *= dinvx;
            douty[index] *= dinvy;
            doutz[index] *= dinvz;
        }
    }
}
