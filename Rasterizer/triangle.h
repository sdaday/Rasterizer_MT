#pragma once

#include "mesh.h"
#include "colour.h"
#include "renderer.h"
#include "light.h"
#include <iostream>
#include <algorithm>
#include <cmath>

// Simple support class for a 2D vector
class vec2D {
public:
    float x, y;

    // Default constructor initializes both components to 0
    vec2D() { x = y = 0.f; };

    // Constructor initializes components with given values
    vec2D(float _x, float _y) : x(_x), y(_y) {}

    // Constructor initializes components from a vec4
    vec2D(vec4 v) {
        x = v[0];
        y = v[1];
    }

    // Display the vector components
    void display() { std::cout << x << '\t' << y << std::endl; }


    vec2D operator-(const vec2D& v) const {
        return vec2D(x - v.x, y - v.y);
    }
};

// Class representing a triangle for rendering purposes
class triangle {
    Vertex v[3];     // Vertices of the triangle
    float area;      // Area of the triangle
    float invArea;   //1/area

    //edge function
    static inline float edge(const vec2D& a, const vec2D& b, float px, float py) {
        const float ex = b.x - a.x;
        const float ey = b.y - a.y;
        const float qx = px - a.x;
        const float qy = py - a.y;
        return qy * ex - qx * ey;
    }

public:
    // Constructor initializes the triangle with three vertices
    // Input Variables:
    // - v1, v2, v3: Vertices defining the triangle
    triangle(const Vertex& v1, const Vertex& v2, const Vertex& v3) {
        v[0] = v1;
        v[1] = v2;
        v[2] = v3;

        const vec2D p0(v[0].p), p1(v[1].p), p2(v[2].p);
        const vec2D e1 = p1 - p0;
        const vec2D e2 = p2 - p0;

        area = std::fabs(e1.x * e2.y - e1.y * e2.x);

        invArea = (area > 0.f) ? (1.f / area) : 0.f;
    }

    // Template function to interpolate values using barycentric coordinates
    // Input Variables:
    // - alpha, beta, gamma: Barycentric coordinates
    // - a1, a2, a3: Values to interpolate
    // Returns the interpolated value
    template <typename T>
    T interpolate(float alpha, float beta, float gamma, T a1, T a2, T a3) {
        return (a1 * alpha) + (a2 * beta) + (a3 * gamma);
    }

    // Draw the triangle on the canvas
    // Input Variables:
    // - renderer: Renderer object for drawing
    // - L: Light object for shading calculations
    // - ka, kd: Ambient and diffuse lighting coefficients
    void draw(Renderer& renderer, Light& L, float ka, float kd) {
        draw(renderer, L, ka, kd, 0, renderer.canvas.getHeight());
    }


    void draw(Renderer& renderer, Light& L, float ka, float kd, int yMin, int yMax) {
        vec2D minV, maxV;

        // Get the screen-space bounds of the triangle
        getBoundsWindow(renderer.canvas, minV, maxV);

        // Skip very small triangles
        if (area < 1.f) return;

        //ache bounds as ints
        int x0 = static_cast<int>(minV.x);
        int y0 = static_cast<int>(minV.y);
        int x1 = static_cast<int>(std::ceil(maxV.x));
        int y1 = static_cast<int>(std::ceil(maxV.y));

        //clip to thread's stripe
        if (y0 < yMin) y0 = yMin;
        if (y1 > yMax) y1 = yMax;
        if (y0 >= y1) return;

        const vec2D p0(v[0].p), p1(v[1].p), p2(v[2].p);

        //normalize light direction once
        vec4 lightDirection = L.omega_i;
        lightDirection.normalise();

        //precompute edge function gradients
        const float e01_dx = -(p1.y - p0.y), e01_dy = (p1.x - p0.x);
        const float e12_dx = -(p2.y - p1.y), e12_dy = (p2.x - p1.x);
        const float e20_dx = -(p0.y - p2.y), e20_dy = (p0.x - p2.x);

        float E01_row = edge(p0, p1, static_cast<float>(x0), static_cast<float>(y0));
        float E12_row = edge(p1, p2, static_cast<float>(x0), static_cast<float>(y0));
        float E20_row = edge(p2, p0, static_cast<float>(x0), static_cast<float>(y0));

        for (int y = y0; y < y1; ++y) {
            float E01 = E01_row;
            float E12 = E12_row;
            float E20 = E20_row;

            for (int x = x0; x < x1; ++x) {
                if (E01 >= 0.f && E12 >= 0.f && E20 >= 0.f) {
                    const float alpha = E01 * invArea;
                    const float beta = E12 * invArea;
                    const float gamma = E20 * invArea;

                    //Early-Z:compute depth first
                    const float depth = beta * v[0].p[2] + gamma * v[1].p[2] + alpha * v[2].p[2];

                    float& z = renderer.zbuffer(x, y);
                    if (depth > 0.001f && z > depth) {

                        //shading
                        colour c = interpolate(beta, gamma, alpha, v[0].rgb, v[1].rgb, v[2].rgb);
                        c.clampColour();

                        vec4 normal = interpolate(beta, gamma, alpha, v[0].normal, v[1].normal, v[2].normal);
                        normal.normalise();

                        const float ndotl = std::max(vec4::dot(lightDirection, normal), 0.0f);
                        colour shaded = (c * kd) * (L.L * ndotl) + (L.ambient * ka);

                        unsigned char r, g, b;
                        shaded.toRGB(r, g, b);
                        renderer.canvas.draw(x, y, r, g, b);

                        z = depth;
                    }
                }
                E01 += e01_dx;
                E12 += e12_dx;
                E20 += e20_dx;
            }

            E01_row += e01_dy;
            E12_row += e12_dy;
            E20_row += e20_dy;
        }
    }


    // Compute the 2D bounds of the triangle
    // Output Variables:
    // - minV, maxV: Minimum and maximum bounds in 2D space
    void getBounds(vec2D& minV, vec2D& maxV) {
        minV = vec2D(v[0].p);
        maxV = vec2D(v[0].p);
        for (unsigned int i = 1; i < 3; i++) {
            minV.x = std::min(minV.x, v[i].p[0]);
            minV.y = std::min(minV.y, v[i].p[1]);
            maxV.x = std::max(maxV.x, v[i].p[0]);
            maxV.y = std::max(maxV.y, v[i].p[1]);
        }
    }

    // Compute the 2D bounds of the triangle, clipped to the canvas
    // Input Variables:
    // - canvas: Reference to the rendering canvas
    // Output Variables:
    // - minV, maxV: Clipped minimum and maximum bounds
    void getBoundsWindow(GamesEngineeringBase::Window& canvas, vec2D& minV, vec2D& maxV) {
        getBounds(minV, maxV);
        minV.x = std::max(minV.x, static_cast<float>(0));
        minV.y = std::max(minV.y, static_cast<float>(0));
        maxV.x = std::min(maxV.x, static_cast<float>(canvas.getWidth()));
        maxV.y = std::min(maxV.y, static_cast<float>(canvas.getHeight()));
    }

    // Debugging utility to display the triangle bounds on the canvas
    // Input Variables:
    // - canvas: Reference to the rendering canvas
    void drawBounds(GamesEngineeringBase::Window& canvas) {
        vec2D minV, maxV;
        getBounds(minV, maxV);

        for (int y = (int)minV.y; y < (int)maxV.y; y++) {
            for (int x = (int)minV.x; x < (int)maxV.x; x++) {
                canvas.draw(x, y, 255, 0, 0);
            }
        }
    }

    // Debugging utility to display the coordinates of the triangle vertices
    void display() {
        for (unsigned int i = 0; i < 3; i++) {
            v[i].p.display();
        }
        std::cout << std::endl;
    }
};
