#include <iostream>
#define _USE_MATH_DEFINES
#include <cmath>

#include "GamesEngineeringBase.h" // Include the GamesEngineeringBase header
#include <algorithm>
#include <chrono>

#include <cmath>
#include "matrix.h"
#include "colour.h"
#include "mesh.h"
#include "zbuffer.h"
#include "renderer.h"
#include "RNG.h"
#include "light.h"
#include "triangle.h"

#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <vector>


// Main rendering function that processes a mesh, transforms its vertices, applies lighting, and draws triangles on the canvas.
// Input Variables:
// - renderer: The Renderer object used for drawing.
// - mesh: Pointer to the Mesh object containing vertices and triangles to render.
// - camera: Matrix representing the camera's transformation.
// - L: Light object representing the lighting parameters.
void render(Renderer& renderer, Mesh* mesh, matrix& camera, Light& L) {
    // Combine perspective, camera, and world transformations for the mesh
    matrix p = renderer.perspective * camera * mesh->world;

    const float W = static_cast<float>(renderer.canvas.getWidth());
    const float H = static_cast<float>(renderer.canvas.getHeight());

    static thread_local std::vector<Vertex> t;
    t.resize(mesh->vertices.size());
    for (size_t i = 0; i < mesh->vertices.size(); ++i) {
        const Vertex& s = mesh->vertices[i];
        Vertex& d = t[i];

        d.p = p * s.p;
        d.p.divideW();

        d.normal = mesh->world * s.normal;
        d.normal.normalise();
        d.p[0] = (d.p[0] + 1.f) * 0.5f * W;
        d.p[1] = (d.p[1] + 1.f) * 0.5f * H;
        d.p[1] = H - d.p[1];

        //copy colours
        d.rgb = s.rgb;
    }

    //using cache vertices
    for (triIndices& ind : mesh->triangles) 
    {
        const Vertex& v0 = t[ind.v[0]];
        const Vertex& v1 = t[ind.v[1]];
        const Vertex& v2 = t[ind.v[2]];

        // Clip triangles with Z-values outside [-1, 1]
        if (fabs(v0.p[2]) > 1.0f || fabs(v1.p[2]) > 1.0f || fabs(v2.p[2]) > 1.0f) continue;

        // Create a triangle object and render it
        triangle tri(v0, v1, v2);
        tri.draw(renderer, L, mesh->ka, mesh->kd);
    }
}


void renderBand(Renderer& renderer, Mesh* mesh, matrix& camera, Light& L, int yMin, int yMax) {
    matrix p = renderer.perspective * camera * mesh->world;

    for (triIndices& ind : mesh->triangles) {
        Vertex t[3];

        for (unsigned int i = 0; i < 3; i++) {
            t[i].p = p * mesh->vertices[ind.v[i]].p;
            t[i].p.divideW();

            t[i].normal = mesh->world * mesh->vertices[ind.v[i]].normal;
            t[i].normal.normalise();

            t[i].p[0] = (t[i].p[0] + 1.f) * 0.5f * static_cast<float>(renderer.canvas.getWidth());
            t[i].p[1] = (t[i].p[1] + 1.f) * 0.5f * static_cast<float>(renderer.canvas.getHeight());
            t[i].p[1] = renderer.canvas.getHeight() - t[i].p[1];

            t[i].rgb = mesh->vertices[ind.v[i]].rgb;
        }

        if (fabs(t[0].p[2]) > 1.0f || fabs(t[1].p[2]) > 1.0f || fabs(t[2].p[2]) > 1.0f) continue;

        triangle tri(t[0], t[1], t[2]);
        tri.draw(renderer, L, mesh->ka, mesh->kd, yMin, yMax); 
    }
}

struct MeshDrawData {
    Mesh* mesh;
    matrix world;
    std::vector<Vertex> tv;   //transformed vertices in screen space
};


static void buildDrawList(Renderer& renderer, const std::vector<Mesh*>& scene, matrix& camera,
    std::vector<MeshDrawData>& out)
{
    out.clear();
    out.resize(scene.size());

    const float W = static_cast<float>(renderer.canvas.getWidth());
    const float H = static_cast<float>(renderer.canvas.getHeight());
    const float halfW = 0.5f * W;
    const float halfH = 0.5f * H;

    for (size_t mi = 0; mi < scene.size(); ++mi) {
        Mesh* mesh = scene[mi];
        MeshDrawData& md = out[mi];
        md.mesh = mesh;
        md.world = mesh->world;

        const matrix p = renderer.perspective * camera * md.world;
        md.tv.resize(mesh->vertices.size());

        for (size_t i = 0; i < mesh->vertices.size(); ++i) {
            const Vertex& src = mesh->vertices[i];
            Vertex& dst = md.tv[i];

            dst.p = p * src.p;
            dst.p.divideW();

            dst.normal = md.world * src.normal;
            dst.normal.normalise();

            dst.p[0] = (dst.p[0] + 1.f) * halfW;
            dst.p[1] = (dst.p[1] + 1.f) * halfH;
            dst.p[1] = H - dst.p[1];

            dst.rgb = src.rgb;
        }
    }
}

struct TriangleRef {
    uint32_t md;          
    uint32_t i0, i1, i2;  
};


class ThreadPool11 {
public:
    static constexpr int kThreads = 11;

    ThreadPool11() {
        threads.reserve(kThreads);

        for (int i = 0; i < kThreads; ++i) {
            threads.emplace_back([this]() { workerLoop(); });
        }
    }

    ~ThreadPool11() {
        {
            std::lock_guard<std::mutex> lk(mtx);

            stop = true;
            generation++;
        }

        cvStart.notify_all();
        for (auto& t : threads) t.join();
    }

    void run(int jobs, const std::function<void(int)>& fn) 
    {
        if (jobs <= 0) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            jobFn = fn;
            numJobs = jobs;
            nextJob.store(0, std::memory_order_relaxed);
            remaining.store(kThreads, std::memory_order_relaxed);

            generation++;
        }
        cvStart.notify_all();

        std::unique_lock<std::mutex> lk(mtx);
        cvDone.wait(lk, [&] { return remaining.load(std::memory_order_relaxed) == 0; });
    }

private:
    std::vector<std::thread> threads;
    std::mutex mtx;
    std::condition_variable cvStart, cvDone;

    std::function<void(int)> jobFn;
    int numJobs = 0;
    std::atomic<int> nextJob{ 0 };
    std::atomic<int> remaining{ 0 };

    bool stop = false;

    uint64_t generation = 0;

    void workerLoop() {
        uint64_t localGen = 0;

        while (true) {
            std::function<void(int)> localFn;
            int localJobs = 0;

            {
                std::unique_lock<std::mutex> lk(mtx);
                cvStart.wait(lk, [&] { return generation != localGen; });

                if (stop) return;

                localGen = generation;
                localFn = jobFn;
                localJobs = numJobs;
            }

            while (true) {
                int j = nextJob.fetch_add(1, std::memory_order_relaxed);
                if (j >= localJobs) break;
                localFn(j);
            }

            int left = remaining.fetch_sub(1, std::memory_order_acq_rel) - 1;

            if (left == 0) {
                std::lock_guard<std::mutex> lk(mtx);
                cvDone.notify_one();
            }
        }
    }
};

static ThreadPool11& getPool11() {
    static ThreadPool11 pool;
    return pool;
}


static void buildBins(const std::vector<MeshDrawData>& drawList, int H, int stripeH,
    std::vector<std::vector<TriangleRef>>& bins)
{
    const int binsNum = (H + stripeH - 1) / stripeH;
    bins.clear();
    bins.resize(binsNum);

    for (uint32_t mdIdx = 0; mdIdx < (uint32_t)drawList.size(); ++mdIdx) {
        const MeshDrawData& md = drawList[mdIdx];
        Mesh* mesh = md.mesh;

        for (const triIndices& ind : mesh->triangles) {
            const Vertex& a = md.tv[ind.v[0]];
            const Vertex& b = md.tv[ind.v[1]];
            const Vertex& c = md.tv[ind.v[2]];

            //z clip
            const float z0 = a.p[2], z1 = b.p[2], z2 = c.p[2];

            if (z0 < -1.f || z0 > 1.f || z1 < -1.f || z1 > 1.f || z2 < -1.f || z2 > 1.f) 
                continue;

            const float yminf = std::min(a.p[1], std::min(b.p[1], c.p[1]));
            const float ymaxf = std::max(a.p[1], std::max(b.p[1], c.p[1]));
            int yMin = static_cast<int>(std::floor(yminf));
            int yMax = static_cast<int>(std::ceil(ymaxf));

            if (yMax <= 0 || yMin >= H) continue;

            yMin = std::max(0, yMin);
            yMax = std::min(H, yMax);

            int b0 = yMin / stripeH;
            int b1 = (yMax - 1) / stripeH;
            b0 = std::max(0, b0);
            b1 = std::min(binsNum - 1, b1);

            TriangleRef ref{ mdIdx, (uint32_t)ind.v[0], (uint32_t)ind.v[1], (uint32_t)ind.v[2] };
            for (int bi = b0; bi <= b1; ++bi) bins[bi].push_back(ref);
        }
    }
}

//muti thread render
void renderMT(Renderer& renderer, const std::vector<Mesh*>& scene, matrix& camera, Light& L,
    int stripeH = 32)
{
    const int H = renderer.canvas.getHeight();

    static std::vector<MeshDrawData> drawList; 
    buildDrawList(renderer, scene, camera, drawList);

	//bins per frame
    static std::vector<std::vector<TriangleRef>> bins;
    buildBins(drawList, H, stripeH, bins);

    //thread11
    ThreadPool11& pool = getPool11();
    const int numBins = static_cast<int>(bins.size());

    pool.run(numBins, [&](int binId) {
        const int y0 = binId * stripeH;
        const int y1 = std::min(H, y0 + stripeH);

        const auto& bin = bins[binId];
        for (const TriangleRef& ref : bin)
        {
            const MeshDrawData& md = drawList[ref.md];
            Mesh* mesh = md.mesh;

            triangle tri(md.tv[ref.i0], md.tv[ref.i1], md.tv[ref.i2]);
            tri.draw(renderer, L, mesh->ka, mesh->kd, y0, y1); 
        }
        });
}


// Test scene function to demonstrate rendering with user-controlled transformations
// No input variables
void sceneTest() {
    Renderer renderer;
    // create light source {direction, diffuse intensity, ambient intensity}
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };
    // camera is just a matrix
    matrix camera = matrix::makeIdentity(); // Initialize the camera with identity matrix

    bool running = true; // Main loop control variable

    std::vector<Mesh*> scene; // Vector to store scene objects

    // Create a sphere and a rectangle mesh
    Mesh mesh = Mesh::makeSphere(1.0f, 10, 20);
    //Mesh mesh2 = Mesh::makeRectangle(-2, -1, 2, 1);

    // add meshes to scene
    scene.push_back(&mesh);
   // scene.push_back(&mesh2); 

    float x = 0.0f, y = 0.0f, z = -4.0f; // Initial translation parameters
    mesh.world = matrix::makeTranslation(x, y, z);
    //mesh2.world = matrix::makeTranslation(x, y, z) * matrix::makeRotateX(0.01f);

    // Main rendering loop
    while (running) {
        renderer.canvas.checkInput(); // Handle user input
        renderer.clear(); // Clear the canvas for the next frame

        // Apply transformations to the meshes
     //   mesh2.world = matrix::makeTranslation(x, y, z) * matrix::makeRotateX(0.01f);
        mesh.world = matrix::makeTranslation(x, y, z);

        // Handle user inputs for transformations
        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;
        if (renderer.canvas.keyPressed('A')) x += -0.1f;
        if (renderer.canvas.keyPressed('D')) x += 0.1f;
        if (renderer.canvas.keyPressed('W')) y += 0.1f;
        if (renderer.canvas.keyPressed('S')) y += -0.1f;
        if (renderer.canvas.keyPressed('Q')) z += 0.1f;
        if (renderer.canvas.keyPressed('E')) z += -0.1f;

        // Render each object in the scene
        for (auto& m : scene)
            render(renderer, m, camera, L);

        renderer.present(); // Display the rendered frame
    }
}

// Utility function to generate a random rotation matrix
// No input variables
matrix makeRandomRotation() {
    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();
    unsigned int r = rng.getRandomInt(0, 3);

    switch (r) {
    case 0: return matrix::makeRotateX(rng.getRandomFloat(0.f, 2.0f * M_PI));
    case 1: return matrix::makeRotateY(rng.getRandomFloat(0.f, 2.0f * M_PI));
    case 2: return matrix::makeRotateZ(rng.getRandomFloat(0.f, 2.0f * M_PI));
    default: return matrix::makeIdentity();
    }
}

// Function to render a scene with multiple objects and dynamic transformations
// No input variables
void scene1() {
    Renderer renderer;
    matrix camera;
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };

    bool running = true;

    std::vector<Mesh*> scene;

    // Create a scene of 40 cubes with random rotations
    for (unsigned int i = 0; i < 20; i++) {
        Mesh* m = new Mesh();
        *m = Mesh::makeCube(1.f);
        m->world = matrix::makeTranslation(-2.0f, 0.0f, (-3 * static_cast<float>(i))) * makeRandomRotation();
        scene.push_back(m);
        m = new Mesh();
        *m = Mesh::makeCube(1.f);
        m->world = matrix::makeTranslation(2.0f, 0.0f, (-3 * static_cast<float>(i))) * makeRandomRotation();
        scene.push_back(m);
    }

    float zoffset = 8.0f; // Initial camera Z-offset
    float step = -0.1f;  // Step size for camera movement

    auto start = std::chrono::high_resolution_clock::now();
    std::chrono::time_point<std::chrono::high_resolution_clock> end;
    int cycle = 0;

    // Main rendering loop
    while (running) {
        renderer.canvas.checkInput();
        renderer.clear();

        camera = matrix::makeTranslation(0, 0, -zoffset); // Update camera position

        // Rotate the first two cubes in the scene
        scene[0]->world = scene[0]->world * matrix::makeRotateXYZ(0.1f, 0.1f, 0.0f);
        scene[1]->world = scene[1]->world * matrix::makeRotateXYZ(0.0f, 0.1f, 0.2f);

        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;

        zoffset += step;
        if (zoffset < -60.f || zoffset > 8.f) {
            step *= -1.f;
            if (++cycle % 2 == 0) {
                end = std::chrono::high_resolution_clock::now();
                std::cout << cycle / 2 << " :" << std::chrono::duration<double, std::milli>(end - start).count() << "ms\n";
                start = std::chrono::high_resolution_clock::now();
            }
        }

        renderMT(renderer, scene, camera, L, 32);

        renderer.present();
    }

    for (auto& m : scene)
        delete m;
}

// Scene with a grid of cubes and a moving sphere
// No input variables
void scene2() {
    Renderer renderer;
    matrix camera = matrix::makeIdentity();
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };

    std::vector<Mesh*> scene;

    struct rRot { float x; float y; float z; }; // Structure to store random rotation parameters
    std::vector<rRot> rotations;

    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();

    // Create a grid of cubes with random rotations
    for (unsigned int y = 0; y < 6; y++) {
        for (unsigned int x = 0; x < 8; x++) {
            Mesh* m = new Mesh();
            *m = Mesh::makeCube(1.f);
            scene.push_back(m);
            m->world = matrix::makeTranslation(-7.0f + (static_cast<float>(x) * 2.f), 5.0f - (static_cast<float>(y) * 2.f), -8.f);
            rRot r{ rng.getRandomFloat(-.1f, .1f), rng.getRandomFloat(-.1f, .1f), rng.getRandomFloat(-.1f, .1f) };
            rotations.push_back(r);
        }
    }

    // Create a sphere and add it to the scene
    Mesh* sphere = new Mesh();
    *sphere = Mesh::makeSphere(1.0f, 10, 20);
    scene.push_back(sphere);
    float sphereOffset = -6.f;
    float sphereStep = 0.1f;
    sphere->world = matrix::makeTranslation(sphereOffset, 0.f, -6.f);

    auto start = std::chrono::high_resolution_clock::now();
    std::chrono::time_point<std::chrono::high_resolution_clock> end;
    int cycle = 0;

    bool running = true;
    while (running) {
        renderer.canvas.checkInput();
        renderer.clear();

        // Rotate each cube in the grid
        for (unsigned int i = 0; i < rotations.size(); i++)
            scene[i]->world = scene[i]->world * matrix::makeRotateXYZ(rotations[i].x, rotations[i].y, rotations[i].z);

        // Move the sphere back and forth
        sphereOffset += sphereStep;
        sphere->world = matrix::makeTranslation(sphereOffset, 0.f, -6.f);
        if (sphereOffset > 6.0f || sphereOffset < -6.0f) {
            sphereStep *= -1.f;
            if (++cycle % 2 == 0) {
                end = std::chrono::high_resolution_clock::now();
                std::cout << cycle / 2 << " :" << std::chrono::duration<double, std::milli>(end - start).count() << "ms\n";
                start = std::chrono::high_resolution_clock::now();
            }
        }

        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;

        renderMT(renderer, scene, camera, L, 32);

        renderer.present();
    }

    for (auto& m : scene)
        delete m;
}

//scene 3: Layered cube walls and high-tess moving sphere
void scene3() {
    Renderer renderer;
    matrix camera = matrix::makeIdentity();
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };

    std::vector<Mesh*> scene;

    struct rRot { float x; float y; float z; };
    std::vector<rRot> rotations;

    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();

    auto tintMesh = [](Mesh* m, const colour& c) {
        m->col = c;
        for (auto& v : m->vertices) v.rgb = c;
        };

    const int gridW = 16;     //horizontal cubes
    const int gridH = 12;     //vertical cubes
    const float spacing = 2.0f;
    const float cubeSize = 1.1f;

    const float layerZ[3] = { -10.0f, -14.0f, -18.0f };

    const colour layerCol[3] = {
        colour(0.85f, 0.85f, 0.85f),
        colour(0.70f, 0.70f, 0.70f),
        colour(0.55f, 0.55f, 0.55f)
    };

    const float startX = -((gridW - 1) * spacing) * 0.5f;
    const float startY = ((gridH - 1) * spacing) * 0.5f;

    for (int layer = 0; layer < 3; ++layer) 
    {
        for (int y = 0; y < gridH; ++y) 
        {
            for (int x = 0; x < gridW; ++x) 
            {
                Mesh* m = new Mesh();
                *m = Mesh::makeCube(cubeSize);
                tintMesh(m, layerCol[layer]);

                rRot r{
                    rng.getRandomFloat(-0.03f, 0.03f),
                    rng.getRandomFloat(-0.03f, 0.03f),
                    rng.getRandomFloat(-0.03f, 0.03f)
                };
                rotations.push_back(r);

                const float px = startX + x * spacing;
                const float py = startY - y * spacing;
                const float pz = layerZ[layer];

                //initial transform
                m->world = matrix::makeTranslation(px, py, pz) * makeRandomRotation();
                scene.push_back(m);
            }
        }
    }

    Mesh* sphere = new Mesh();
    *sphere = Mesh::makeSphere(3.2f, 28, 56);
    tintMesh(sphere, colour(0.95f, 0.95f, 0.95f));
    scene.push_back(sphere);

    float sphereX = -10.0f;
    float sphereStep = 0.18f;
    const float sphereZ = -11.5f;   
    const float sphereY = -1.0f;

    float zoffset = 6.0f;  
    float zstep = -0.08f;

    auto start = std::chrono::high_resolution_clock::now();
    std::chrono::time_point<std::chrono::high_resolution_clock> end;
    int cycle = 0;

    bool running = true;
    while (running) {
        renderer.canvas.checkInput();
        renderer.clear();

        camera = matrix::makeTranslation(0.f, 0.f, -zoffset);

        zoffset += zstep;
        if (zoffset < -40.f || zoffset > 6.f) {
            zstep *= -1.f;
            if (++cycle % 2 == 0) {
                end = std::chrono::high_resolution_clock::now();
                std::cout << cycle / 2 << " :"
                    << std::chrono::duration<double, std::milli>(end - start).count()
                    << "ms\n";
                start = std::chrono::high_resolution_clock::now();
            }
        }

        //cube
        for (size_t i = 0; i < rotations.size(); ++i) {
            scene[i]->world =
                scene[i]->world *
                matrix::makeRotateXYZ(rotations[i].x, rotations[i].y, rotations[i].z);
        }

        //sphere
        sphereX += sphereStep;
        if (sphereX > 10.0f || sphereX < -10.0f) sphereStep *= -1.f;
        sphere->world = matrix::makeTranslation(sphereX, sphereY, sphereZ);

        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;


        renderMT(renderer, scene, camera, L, 32);
        renderer.present();
    }

    for (auto& m : scene)
        delete m;
}



// Entry point of the application
// No input variables
int main() {
    // Uncomment the desired scene function to run
    //scene1();
    //scene2();
    //sceneTest(); 
    
    scene3();

    return 0;
}