/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "vulkan_viewport_pass.hpp"

#include "config.h"
#include "core/logger.hpp"
#include "core/services.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "rendering/output_image_pool.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/vulkan_wait.hpp"
#include "viewport_pass_graph.hpp"
#include "vulkan_environment_pass.hpp"
#include "vulkan_mesh_pass.hpp"
#include "vulkan_scene_image_uploader.hpp"
#include "window/vulkan_barrier2.hpp"
#include "window/vulkan_context.hpp"
#include "window/vulkan_result.hpp"

#include "rendering/render_constants.hpp"
#include "viewport/aperture_focus.frag.spv.h"
#include "viewport/aperture_prefilter.frag.spv.h"
#include "viewport/aperture_present.frag.spv.h"
#include "viewport/aperture_preview.frag.spv.h"
#include "viewport/frustum.vert.spv.h"
#include "viewport/grid.frag.spv.h"
#include "viewport/grid.vert.spv.h"
#include "viewport/overlay.frag.spv.h"
#include "viewport/overlay.vert.spv.h"
#include "viewport/pivot.frag.spv.h"
#include "viewport/pivot.vert.spv.h"
#include "viewport/scene.frag.spv.h"
#include "viewport/scene_spatial.frag.spv.h"
#include "viewport/screen_quad.vert.spv.h"
#include "viewport/shape_overlay.frag.spv.h"
#include "viewport/shape_overlay.vert.spv.h"
#include "viewport/textured_overlay.frag.spv.h"
#include "viewport/textured_overlay.vert.spv.h"
#include "viewport/vignette.frag.spv.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <glm/packing.hpp>
#include <limits>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::vis {

    namespace {

        [[nodiscard]] const char* waitOutcomeLabel(const lfs::rendering::WaitOutcome outcome) noexcept {
            using lfs::rendering::WaitOutcome;
            switch (outcome) {
            case WaitOutcome::Ready: return "Ready";
            case WaitOutcome::Cancelled: return "Cancelled";
            case WaitOutcome::Shutdown: return "Shutdown";
            case WaitOutcome::Quarantined: return "Quarantined";
            }
            return "Unknown";
        }

        [[nodiscard]] std::string formatWaitFailure(
            const lfs::Result<lfs::rendering::WaitOutcome>& outcome) {
            if (outcome.has_value()) {
                return waitOutcomeLabel(*outcome);
            }
            return std::string(outcome.error().detail());
        }

        struct Vertex {
            glm::vec2 position;
            glm::vec2 uv;
        };

        struct FramebufferRect {
            std::int32_t x = 0;
            std::int32_t y = 0;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
        };

        struct VignettePush {
            glm::vec4 viewport_intensity_radius{0.0f};
            glm::vec4 softness_padding{0.0f};
        };

        struct GridUniform {
            glm::mat4 view_projection{1.0f};
            glm::vec4 view_position_plane{0.0f};
            glm::vec4 opacity_ortho{0.0f};
            glm::vec4 pivot_radius{0.0f};
            glm::vec4 ray_origin{0.0f};
            glm::vec4 ray_origin_x{0.0f};
            glm::vec4 ray_origin_y{0.0f};
            glm::vec4 ray_dir{0.0f};
            glm::vec4 ray_dir_x{0.0f};
            glm::vec4 ray_dir_y{0.0f};
        };

        struct GridPush {
            std::int32_t grid_index = 0;
        };

        struct PivotPush {
            glm::vec4 center_size{0.0f};
            glm::vec4 color_opacity{0.26f, 0.59f, 0.98f, 1.0f};
        };

        struct ScenePush {
            glm::vec2 uv_scale{1.0f, 1.0f};
            glm::vec2 uv_clamp_max{1.0f, 1.0f};
        };

        struct TexturedOverlayPush {
            glm::vec4 tint_opacity{1.0f, 1.0f, 1.0f, 0.8f};
            glm::vec4 effects{0.0f};
            // x,y: viewport origin (framebuffer px). z,w: viewport size (framebuffer px).
            glm::vec4 viewport_rect{0.0f, 0.0f, 0.0f, 0.0f};
            // x: depth_available, y: flip-y, z/w unused.
            glm::vec4 depth_params{0.0f, 0.0f, 0.0f, 0.0f};
            // xy = uv_scale, zw = uv_clamp_max for padded splat depth.
            glm::vec4 uv_region{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ndc_to_view_coeffs{0.0f};
        };

        struct ShapeOverlayPush {
            // x,y: viewport origin (framebuffer px). z,w: viewport size (framebuffer px).
            glm::vec4 viewport_rect{0.0f, 0.0f, 0.0f, 0.0f};
            // x: depth_available (1.0 = sample splat depth, 0.0 = skip fade),
            // y: flip-y when sampling depth UV. z,w unused (or thickness/projection).
            glm::vec4 params{0.0f, 0.0f, 0.0f, 0.0f};
            // xy = uv_scale, zw = uv_clamp_max for padded splat depth.
            glm::vec4 uv_region{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ndc_to_view_coeffs{0.0f};
        };

        struct FrustumPush {
            glm::vec4 viewport_rect{0.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4 params{0.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4 uv_region{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ndc_to_view_coeffs{0.0f};
            glm::mat4 view{1.0f};
            glm::vec4 viewport_panel{0.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4 projection{0.0f, 0.0f, 0.0f, 0.0f};
        };
        // 160 bytes exceeds the 128-byte Vulkan minimum for maxPushConstantsSize.
        // createPipeline checks the actual physical-device limit before creating the layout.
        static_assert(sizeof(FrustumPush) <= 256);

        constexpr std::uint32_t kFrustumVertexCount = 13 * 6;
        constexpr float kFrustumLineThickness = 1.5f;

        [[nodiscard]] VkDescriptorSet descriptorSetFromId(const std::uintptr_t texture_id) {
            return reinterpret_cast<VkDescriptorSet>(texture_id);
        }

        [[nodiscard]] FramebufferRect toFramebufferRect(
            const VulkanViewportPassParams& params,
            const glm::vec2& viewport_pos,
            const glm::vec2& viewport_size,
            const VkExtent2D extent) {
            const float sx = params.framebuffer_scale.x > 0.0f ? params.framebuffer_scale.x : 1.0f;
            const float sy = params.framebuffer_scale.y > 0.0f ? params.framebuffer_scale.y : 1.0f;
            const int x0 = std::clamp(static_cast<int>(std::lround(viewport_pos.x * sx)),
                                      0, static_cast<int>(extent.width));
            const int y0 = std::clamp(static_cast<int>(std::lround(viewport_pos.y * sy)),
                                      0, static_cast<int>(extent.height));
            const int x1 = std::clamp(static_cast<int>(std::lround((viewport_pos.x + viewport_size.x) * sx)),
                                      0, static_cast<int>(extent.width));
            const int y1 = std::clamp(static_cast<int>(std::lround((viewport_pos.y + viewport_size.y) * sy)),
                                      0, static_cast<int>(extent.height));
            return {
                .x = x0,
                .y = y0,
                .width = static_cast<std::uint32_t>(std::max(x1 - x0, 0)),
                .height = static_cast<std::uint32_t>(std::max(y1 - y0, 0)),
            };
        }

        [[nodiscard]] FramebufferRect toFramebufferRect(
            const VulkanViewportPassParams& params,
            const VkExtent2D extent) {
            return toFramebufferRect(params, params.viewport_pos, params.viewport_size, extent);
        }

        [[nodiscard]] FramebufferRect toFramebufferRect(
            const VulkanViewportPassParams& params,
            const VulkanViewportGridOverlay& grid,
            const VkExtent2D extent) {
            return toFramebufferRect(params, grid.viewport_pos, grid.viewport_size, extent);
        }
    } // namespace

    struct VulkanViewportPass::Impl {
        VkDevice device = VK_NULL_HANDLE;
        VulkanContext* context = nullptr;
        VmaAllocator allocator = VK_NULL_HANDLE;
        VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
        VkQueue graphics_queue = VK_NULL_HANDLE;
        std::uint32_t graphics_queue_family = 0;
        VkFormat color_format = VK_FORMAT_UNDEFINED;
        VkFormat depth_stencil_format = VK_FORMAT_UNDEFINED;
        std::size_t frames_in_flight = 1;

        VkBuffer quad_buffer = VK_NULL_HANDLE;
        VmaAllocation quad_allocation = VK_NULL_HANDLE;
        bool quad_flip_y = false;
        bool quad_initialized = false;

        struct DynamicBuffer {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            std::size_t capacity = 0;
            std::uint32_t count = 0;
        };

        struct FrameResources {
            DynamicBuffer overlay;
            DynamicBuffer shape_overlay;
            DynamicBuffer ui_shape_overlay;
            DynamicBuffer textured_overlay;
            DynamicBuffer ui_textured_overlay;
            DynamicBuffer grid_uniform;
            DynamicBuffer frustum_instances;
            const VulkanViewportFrustumOverlayData* uploaded_frustum_overlay = nullptr;
            std::uint64_t uploaded_frustum_overlay_generation = 0;
            VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
            VkDescriptorSet grid_descriptor_set = VK_NULL_HANDLE;
            VkDescriptorSet frustum_descriptor_set = VK_NULL_HANDLE;
            VkDescriptorSet shape_overlay_descriptor_set = VK_NULL_HANDLE;
            VkImageView bound_shape_overlay_depth_view = VK_NULL_HANDLE;
            std::uint64_t bound_shape_overlay_depth_revision = 0;
            bool scene_split_active = false;
            bool use_left_mesh_depth = false;
        };
        std::vector<FrameResources> frame_resources;

        VkSampler scene_sampler = VK_NULL_HANDLE;
        VkDescriptorSetLayout scene_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool scene_descriptor_pool = VK_NULL_HANDLE;
        VulkanSceneImageUploader scene_image_uploader;
        VulkanMeshPass mesh_pass;
        VulkanEnvironmentPass environment_pass;
        VulkanDepthBlitPass depth_blit_pass;
        VulkanDepthBlitPass split_depth_blit_pass;
        VulkanSplitViewPass split_view_pass;

        VkDescriptorSetLayout grid_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool grid_descriptor_pool = VK_NULL_HANDLE;

        VkDescriptorSetLayout frustum_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool frustum_descriptor_pool = VK_NULL_HANDLE;

        VkSampler shape_overlay_depth_sampler = VK_NULL_HANDLE;
        VkImage shape_overlay_dummy_depth_image = VK_NULL_HANDLE;
        VmaAllocation shape_overlay_dummy_depth_alloc = VK_NULL_HANDLE;
        VkImageView shape_overlay_dummy_depth_view = VK_NULL_HANDLE;
        std::string shape_overlay_dummy_depth_vram_label;
        VkDescriptorSetLayout shape_overlay_descriptor_layout = VK_NULL_HANDLE;
        VkDescriptorPool shape_overlay_descriptor_pool = VK_NULL_HANDLE;

        VkPipelineLayout scene_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline scene_pipeline = VK_NULL_HANDLE;
        VkPipeline autofocus_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout autofocus_layout = VK_NULL_HANDLE;
        VkPipeline aperture_present_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout aperture_present_layout = VK_NULL_HANDLE;
        VkPipeline aperture_prefilter_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout aperture_prefilter_layout = VK_NULL_HANDLE;
        VkPipeline aperture_preview_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout aperture_preview_layout = VK_NULL_HANDLE;
        VkDescriptorSetLayout aperture_depth_layout = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> aperture_depth_sets;
        // Six blur bands followed by the background fill. Shared with the
        // atlas allocator so the prefilter and gather cannot disagree on size.
        using ApertureScales = std::array<int, 7>;
        struct AperturePreviewPush {
            glm::ivec2 origin;
            glm::ivec2 size;
            glm::vec2 depth_coefficients;
            float reciprocal_focus;
            float aperture_pixels;
            float focus_range;
            float falloff;
            int layer_stride;
            int autofocus;
            float focus_step;
            int dof_quality = default_dof_quality;
            glm::ivec2 splat_size;
            int gather_pass = 0;
            int compare_mesh_depth = 0;
            int has_environment = 0;
            int has_blended_mesh = 0;
            int apply_ppisp = 0;
            int separate_response = 0;
            int layer_columns = 1;
            int layer_width = 0;
            ApertureScales scales{};
        };
        static_assert(sizeof(AperturePreviewPush) <= 128);
        struct AperturePush {
            glm::ivec2 origin;
            float chromatic_shift;
            float chromatic_edge_bias;
        };
        struct ApertureImage {
            VkImage image = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDescriptorSet set = VK_NULL_HANDLE;
            VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        };
        std::array<ApertureImage, 2> focus_history{};
        int focus_index = -1;
        bool aperture_recorded = false;
        bool offscreen = false;
        std::uint64_t focus_projection_generation = 0;
        VkBuffer focus_readback = VK_NULL_HANDLE;
        VmaAllocation focus_allocation = VK_NULL_HANDLE;
        std::chrono::steady_clock::time_point focus_time{};
        ApertureImage aperture_source;
        ApertureImage aperture_environment;
        // Nearest transparent depth, nearest color, rear color, rear depth moment and pinhole color.
        std::array<ApertureImage, 5> aperture_mesh;
        bool aperture_environment_ready = false;
        ApertureImage aperture_preview;
        ApertureImage aperture_layers;
        ApertureImage aperture_gather;
        VkDescriptorPool aperture_pool = VK_NULL_HANDLE;
        struct ApertureResources {
            VkExtent2D view{};
            VkExtent2D mesh{};
            bool defocus = false;
            bool separate_response = false;

            bool operator==(const ApertureResources& rhs) const {
                return view.width == rhs.view.width && view.height == rhs.view.height &&
                       mesh.width == rhs.mesh.width && mesh.height == rhs.mesh.height &&
                       defocus == rhs.defocus && separate_response == rhs.separate_response;
            }
        };
        struct ApertureAtlas {
            VkExtent2D layers{};
            VkExtent2D gather{};
            uint32_t columns = 1;
            ApertureScales scales{};
        };
        ApertureResources aperture_resources{};
        ApertureAtlas aperture_atlas{};
        std::optional<ApertureResources> failed_aperture_resources;
        std::uint64_t aperture_last_use = 0;
        VkPipelineLayout scene_spatial_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline scene_spatial_pipeline = VK_NULL_HANDLE;
        bool scene_spatial_pipeline_failed = false;
        SceneUpscalerSelection scene_upscaler_selection{};
        std::optional<SceneUpscalerSelection> logged_scene_upscaler_selection;
        VkPipelineLayout vignette_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline vignette_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout grid_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline grid_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout overlay_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline overlay_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout shape_overlay_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline shape_overlay_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout textured_overlay_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline textured_overlay_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout pivot_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pivot_pipeline = VK_NULL_HANDLE;
        VkPipelineLayout frustum_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline frustum_pipeline = VK_NULL_HANDLE;

        // Declarative pass-graph: record() runs this ordered set of sub-passes, each gated by its
        // own active() condition, rebinding shared viewport/quad state between them.
        ViewportPassGraph graph_;
        std::vector<std::unique_ptr<ViewportSubPass>> graph_passes_;

        [[nodiscard]] bool init(VulkanContext& ctx) {
            if (device != VK_NULL_HANDLE) {
                return true;
            }
            this->context = &ctx;
            device = ctx.device();
            allocator = ctx.allocator();
            pipeline_cache = ctx.pipelineCache();
            graphics_queue = ctx.graphicsQueue();
            graphics_queue_family = ctx.graphicsQueueFamily();
            color_format = ctx.swapchainFormat();
            depth_stencil_format = ctx.depthStencilFormat();
            frames_in_flight = std::max<std::size_t>(1, ctx.framesInFlight());
            frame_resources.resize(frames_in_flight);
            if (device == VK_NULL_HANDLE || allocator == VK_NULL_HANDLE ||
                graphics_queue == VK_NULL_HANDLE || color_format == VK_FORMAT_UNDEFINED ||
                depth_stencil_format == VK_FORMAT_UNDEFINED) {
                LOG_ERROR("Vulkan viewport pass requires an initialized context (device={:#x}, allocator={:#x}, graphics_queue={:#x}, color_format={}, depth_stencil_format={}, frame_count={}) ({}:{})",
                          vkHandleValue(device),
                          reinterpret_cast<std::uintptr_t>(allocator),
                          vkHandleValue(graphics_queue),
                          static_cast<int>(color_format),
                          static_cast<int>(depth_stencil_format),
                          frames_in_flight,
                          __FILE__,
                          __LINE__);
                device = VK_NULL_HANDLE;
                return false;
            }

            if (!createSampler() || !scene_image_uploader.init(ctx, scene_sampler) ||
                !createSceneDescriptors() || !createGridResources() ||
                !createFrustumResources() ||
                !createShapeOverlayDescriptors() ||
                !createQuadBuffer() || !createPipelines()) {
                reset();
                return false;
            }
            if (!mesh_pass.init(ctx, color_format, depth_stencil_format,
                                [rendering = services().renderingOrNull()] {
                                    if (rendering)
                                        rendering->markDirty(DirtyFlag::OVERLAY, FrameReason::AsyncCompletion, "collision_upload");
                                })) {
                LOG_ERROR("Vulkan viewport pass: mesh sub-pass init failed");
                reset();
                return false;
            }
            if (!environment_pass.init(ctx, color_format, depth_stencil_format, quad_buffer)) {
                LOG_ERROR("Vulkan viewport pass: environment sub-pass init failed");
                reset();
                return false;
            }
            if (!depth_blit_pass.init(ctx, color_format, depth_stencil_format, quad_buffer)) {
                LOG_ERROR("Vulkan viewport pass: depth-blit sub-pass init failed");
                reset();
                return false;
            }
            if (!split_depth_blit_pass.init(ctx, color_format, depth_stencil_format, quad_buffer)) {
                LOG_ERROR("Vulkan viewport pass: split depth-blit sub-pass init failed");
                reset();
                return false;
            }
            if (!split_view_pass.init(ctx, color_format, depth_stencil_format, quad_buffer)) {
                LOG_ERROR("Vulkan viewport pass: split-view sub-pass init failed");
                reset();
                return false;
            }
            registerGraphPasses();
            graph_.finalize();
            return true;
        }

        // Registers a sub-pass into graph_. active() is the authoritative draw condition: the graph
        // skips the pass when it returns false, so the matching recordXxx asserts the precondition
        // rather than re-checking it.
        void addGraphPass(const char* name, ViewportPhase phase,
                          LambdaSubPass::ActiveFn active, LambdaSubPass::RecordFn record) {
            graph_passes_.push_back(
                std::make_unique<LambdaSubPass>(name, phase, std::move(active), std::move(record)));
            graph_.add(*graph_passes_.back());
        }

        void registerGraphPasses() {
            using P = ViewportPhase;
            const auto rect_of = [](const ViewportRecordContext& c) {
                return FramebufferRect{c.rect_x, c.rect_y, c.rect_w, c.rect_h};
            };
            addGraphPass(
                "environment", P::Background,
                [this](const VulkanViewportPassParams& p) {
                    return p.environment.enabled && environment_pass.hasTexture(p.frame_slot);
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordEnvironmentPass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "scene", P::Scene,
                [this](const VulkanViewportPassParams& p) {
                    if (sceneSplitActive(p)) {
                        return true;
                    }
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return scene_image_uploader.hasImage() && scene_pipeline != VK_NULL_HANDLE &&
                           frame.scene_descriptor_set != VK_NULL_HANDLE;
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordScenePass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "point_pick_surface_hover", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    return surfaceHoverDepth(p) != nullptr &&
                           surfaceHoverPass(p).hasDepth(p.frame_slot);
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordSurfaceHover(c, p);
                });
            addGraphPass(
                "depth_blit", P::DepthBlit,
                [this](const VulkanViewportPassParams& p) {
                    if (p.mesh_items.empty() && (!p.aperture_enabled || p.aperture_radius == 0.0f)) {
                        return false;
                    }
                    if (!sceneSplitActive(p)) {
                        return depth_blit_pass.hasDepth(p.frame_slot);
                    }
                    return (!p.mesh_panels.empty() && depth_blit_pass.hasDepth(p.frame_slot)) ||
                           (p.mesh_panels.size() > 1 && split_depth_blit_pass.hasDepth(p.frame_slot));
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordDepthBlitPass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "mesh", P::Geometry,
                [](const VulkanViewportPassParams& p) { return !p.mesh_items.empty(); },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordMeshPass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "aperture", P::Geometry,
                [](const VulkanViewportPassParams& p) {
                    return needsLensFilter(p) && p.aperture_frame;
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    const auto rect = rect_of(c);
                    aperture_recorded = recordAperture(rect, p);
                    if (p.aperture_radius > 0.0f && context->hasActiveRendering() && p.mesh_items.empty() && rect.width && rect.height &&
                        depth_blit_pass.hasDepth(p.frame_slot)) {
                        // Splat-only views normally leave the hardware depth clear.
                        // The post effect needs splat depth, but the grid must see
                        // the same attachment it sees with the effect switched off.
                        VkClearAttachment depth{};
                        depth.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                        depth.clearValue.depthStencil.depth = 1.0f;
                        const VkClearRect region{{{rect.x, rect.y}, {rect.width, rect.height}}, 0, 1};
                        vkCmdClearAttachments(c.cmd, 1, &depth, 1, &region);
                    }
                });
            addGraphPass(
                "scene_capture", P::Geometry,
                [this](const VulkanViewportPassParams& p) {
                    return p.record_scene_capture && (!needsLensFilter(p) || aperture_recorded);
                },
                [](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    (void)p.record_scene_capture(p.scene_capture_context, c.cmd);
                });
            addGraphPass(
                "textured_overlay", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.textured_overlay.count > 0 && textured_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.textured_overlay.buffer != VK_NULL_HANDLE && !texturedOverlays(p).empty();
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    recordTexturedOverlayPass(c, p, texturedOverlays(p), frame.textured_overlay,
                                              c.world_depth_params_push);
                });
            addGraphPass(
                "base_overlay", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return overlaySplit(frame, p).base > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                           frame.overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordBaseOverlayPass(c.cmd, p);
                });
            addGraphPass(
                "world_shape_overlay", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.shape_overlay.count > 0 && shape_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.shape_overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordWorldShapePass(c, p);
                });
            addGraphPass(
                "frustum", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.frustum_instances.count > 0 && frustum_pipeline != VK_NULL_HANDLE &&
                           frame.frustum_descriptor_set != VK_NULL_HANDLE &&
                           frame.shape_overlay_descriptor_set != VK_NULL_HANDLE &&
                           frame.frustum_instances.buffer != VK_NULL_HANDLE && !frustumBatches(p).empty();
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordFrustumPass(c, p);
                });
            addGraphPass(
                "pivot", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    return !p.pivot_overlays.empty() && pivot_pipeline != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordPivotPass(c.cmd, p);
                });
            addGraphPass(
                "grid", P::WorldOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.grid_uniform.count > 0 && grid_pipeline != VK_NULL_HANDLE &&
                           frame.grid_descriptor_set != VK_NULL_HANDLE &&
                           frame.grid_uniform.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordGridOverlays(c.cmd, c.extent, p);
                });
            addGraphPass(
                "vignette", P::Effect,
                [this](const VulkanViewportPassParams& p) {
                    return p.vignette_enabled && vignette_pipeline != VK_NULL_HANDLE;
                },
                [this, rect_of](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordVignettePass(c.cmd, rect_of(c), p);
                });
            addGraphPass(
                "ui_shape_overlay", P::UiOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.ui_shape_overlay.count > 0 && shape_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.ui_shape_overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordUiShapePass(c, p);
                });
            addGraphPass(
                "ui_textured_overlay", P::UiOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return frame.ui_textured_overlay.count > 0 && textured_overlay_pipeline != VK_NULL_HANDLE &&
                           frame.ui_textured_overlay.buffer != VK_NULL_HANDLE && !p.ui_textured_overlays.empty();
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    // UI text and icons always draw in front when depth_params is zero.
                    recordTexturedOverlayPass(c, p, p.ui_textured_overlays, frame.ui_textured_overlay,
                                              glm::vec4(0.0f));
                });
            addGraphPass(
                "post_ui_overlay", P::UiOverlay,
                [this](const VulkanViewportPassParams& p) {
                    const auto& frame = resourcesForFrame(p.frame_slot);
                    return overlaySplit(frame, p).post_ui > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                           frame.overlay.buffer != VK_NULL_HANDLE;
                },
                [this](const ViewportRecordContext& c, const VulkanViewportPassParams& p) {
                    recordPostUiOverlayPass(c.cmd, p);
                });
        }

        [[nodiscard]] const std::vector<VulkanViewportTexturedOverlay>& texturedOverlays(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->textured_overlays
                       : params.textured_overlays;
        }

        [[nodiscard]] const std::vector<VulkanViewportTexturedOverlayVertex>& texturedMeshVertices(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->textured_mesh_vertices
                       : params.textured_mesh_vertices;
        }

        [[nodiscard]] const std::vector<VulkanViewportFrustumInstance>& frustumInstances(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->frustum_instances
                       : params.frustum_instances;
        }

        [[nodiscard]] const std::vector<VulkanViewportFrustumBatch>& frustumBatches(
            const VulkanViewportPassParams& params) const {
            return params.frustum_overlay_data
                       ? params.frustum_overlay_data->frustum_batches
                       : params.frustum_batches;
        }

        [[nodiscard]] bool createBuffer(const VkDeviceSize size,
                                        const VkBufferUsageFlags usage,
                                        VkBuffer& buffer,
                                        VmaAllocation& allocation) const {
            VkBufferCreateInfo buffer_info{};
            buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            buffer_info.size = size;
            buffer_info.usage = usage;
            buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo allocation_info{};
            allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocation_info.flags = usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                        ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                                        : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

            const VkResult result =
                vmaCreateBuffer(allocator, &buffer_info, &allocation_info, &buffer, &allocation, nullptr);
            if (result != VK_SUCCESS) {
                buffer = VK_NULL_HANDLE;
                allocation = VK_NULL_HANDLE;
                return reportVkFailure(
                    "vmaCreateBuffer(allocator, &buffer_info, &allocation_info, &buffer, &allocation, nullptr)",
                    result,
                    std::format("Viewport host-visible buffer allocation failed (allocator={:#x}, requested_size={}, usage={:#x})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                size,
                                static_cast<std::uint32_t>(usage)));
            }
            return true;
        }

        [[nodiscard]] bool writeAllocation(const VmaAllocation allocation,
                                           const void* const source,
                                           const VkDeviceSize size) const {
            if (allocation == VK_NULL_HANDLE || !source || size == 0) {
                return logVkFailure(std::format(
                    "Viewport buffer write requires an allocation, source pointer, and non-zero size (allocation={:#x}, source={:#x}, write_size={}) ({}:{})",
                    reinterpret_cast<std::uintptr_t>(allocation),
                    reinterpret_cast<std::uintptr_t>(source),
                    size,
                    __FILE__,
                    __LINE__));
            }
            void* mapped = nullptr;
            const VkResult map_result = vmaMapMemory(allocator, allocation, &mapped);
            if (map_result != VK_SUCCESS) {
                return reportVkFailure(
                    "vmaMapMemory(allocator, allocation, &mapped)",
                    map_result,
                    std::format("Viewport buffer allocation could not be mapped (allocator={:#x}, allocation={:#x}, source={:#x}, write_size={})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                reinterpret_cast<std::uintptr_t>(allocation),
                                reinterpret_cast<std::uintptr_t>(source),
                                size));
            }
            if (mapped == nullptr) {
                return logVkFailure(std::format(
                    "Viewport buffer mapping returned success with a null pointer (allocator={:#x}, allocation={:#x}, source={:#x}, write_size={}, mapped={:#x}) ({}:{})",
                    reinterpret_cast<std::uintptr_t>(allocator),
                    reinterpret_cast<std::uintptr_t>(allocation),
                    reinterpret_cast<std::uintptr_t>(source),
                    size,
                    reinterpret_cast<std::uintptr_t>(mapped),
                    __FILE__,
                    __LINE__));
            }
            std::memcpy(mapped, source, static_cast<std::size_t>(size));
            const VkResult flush_result = vmaFlushAllocation(allocator, allocation, 0, size);
            vmaUnmapMemory(allocator, allocation);
            if (flush_result != VK_SUCCESS) {
                return reportVkFailure(
                    "vmaFlushAllocation(allocator, allocation, 0, size)",
                    flush_result,
                    std::format("Viewport buffer flush failed (allocator={:#x}, allocation={:#x}, offset=0, flush_size={})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                reinterpret_cast<std::uintptr_t>(allocation),
                                size));
            }
            return true;
        }

        [[nodiscard]] FrameResources& resourcesForFrame(const std::size_t frame_slot) {
            if (frame_slot >= frame_resources.size()) [[unlikely]] {
                throw std::logic_error(std::format(
                    "Viewport frame slot is outside the resource ring (frame_slot={}, ring_size={}) ({}:{})",
                    frame_slot,
                    frame_resources.size(),
                    __FILE__,
                    __LINE__));
            }
            return frame_resources[frame_slot];
        }

        [[nodiscard]] const FrameResources& resourcesForFrame(const std::size_t frame_slot) const {
            if (frame_slot >= frame_resources.size()) [[unlikely]] {
                throw std::logic_error(std::format(
                    "Viewport frame slot is outside the resource ring (frame_slot={}, ring_size={}) ({}:{})",
                    frame_slot,
                    frame_resources.size(),
                    __FILE__,
                    __LINE__));
            }
            return frame_resources[frame_slot];
        }

        void destroyDynamicBuffer(DynamicBuffer& resource) const {
            if (resource.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator, resource.buffer, resource.allocation);
            }
            resource = {};
        }

        [[nodiscard]] bool ensureDynamicBuffer(DynamicBuffer& resource,
                                               const std::size_t element_count,
                                               const std::size_t element_size,
                                               const std::size_t initial_capacity,
                                               const VkBufferUsageFlags usage) const {
            if (element_count == 0) {
                resource.count = 0;
                return true;
            }
            if (resource.buffer != VK_NULL_HANDLE && resource.capacity >= element_count) {
                return true;
            }

            destroyDynamicBuffer(resource);
            std::size_t capacity = initial_capacity;
            while (capacity < element_count) {
                capacity *= 2;
            }
            if (!createBuffer(static_cast<VkDeviceSize>(element_size * capacity),
                              usage,
                              resource.buffer,
                              resource.allocation)) {
                resource = {};
                return false;
            }
            resource.capacity = capacity;
            return true;
        }

        [[nodiscard]] bool createSampler() {
            VkSamplerCreateInfo sampler_info{};
            sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sampler_info.magFilter = VK_FILTER_LINEAR;
            sampler_info.minFilter = VK_FILTER_LINEAR;
            sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.maxLod = 1.0f;
            if (!vk_try_bool(
                    vkCreateSampler(device, &sampler_info, nullptr, &scene_sampler),
                    "vkCreateSampler(device, &sampler_info, nullptr, &scene_sampler)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene sampler creation failed (device={:#x}, mag_filter={}, min_filter={}, address_mode={})",
                        vkHandleValue(device),
                        static_cast<int>(sampler_info.magFilter),
                        static_cast<int>(sampler_info.minFilter),
                        static_cast<int>(sampler_info.addressModeU)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_SAMPLER,
                                        scene_sampler,
                                        "viewport.scene.sampler");
            return true;
        }

        [[nodiscard]] bool createSceneDescriptors() {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &scene_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &scene_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        scene_descriptor_layout,
                                        "viewport.scene.descriptor.layout");

            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size());
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count};
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = descriptor_count;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &pool_info, nullptr, &scene_descriptor_pool),
                    "vkCreateDescriptorPool(device, &pool_info, nullptr, &scene_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        scene_descriptor_pool,
                                        "viewport.scene.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(frame_resources.size(), scene_descriptor_layout);
            std::vector<VkDescriptorSet> sets(frame_resources.size(), VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = scene_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport scene descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(scene_descriptor_pool),
                        vkHandleValue(scene_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].scene_descriptor_set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "viewport.scene.descriptor[{}]",
                                             i);
            }
            return true;
        }

        [[nodiscard]] bool createGridResources() {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &grid_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &grid_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport grid descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        grid_descriptor_layout,
                                        "viewport.grid.descriptor.layout");

            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size());
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count};
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = descriptor_count;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &pool_info, nullptr, &grid_descriptor_pool),
                    "vkCreateDescriptorPool(device, &pool_info, nullptr, &grid_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport grid descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        grid_descriptor_pool,
                                        "viewport.grid.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(frame_resources.size(), grid_descriptor_layout);
            std::vector<VkDescriptorSet> sets(frame_resources.size(), VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = grid_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport grid descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(grid_descriptor_pool),
                        vkHandleValue(grid_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].grid_descriptor_set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "viewport.grid.descriptor[{}]",
                                             i);
            }

            return true;
        }

        [[nodiscard]] bool createFrustumResources() {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &frustum_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &frustum_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport frustum descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        frustum_descriptor_layout,
                                        "viewport.frustum.descriptor.layout");

            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size());
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptor_count};
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = descriptor_count;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &pool_info, nullptr, &frustum_descriptor_pool),
                    "vkCreateDescriptorPool(device, &pool_info, nullptr, &frustum_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport frustum descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        frustum_descriptor_pool,
                                        "viewport.frustum.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(frame_resources.size(), frustum_descriptor_layout);
            std::vector<VkDescriptorSet> sets(frame_resources.size(), VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = frustum_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport frustum descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(frustum_descriptor_pool),
                        vkHandleValue(frustum_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].frustum_descriptor_set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "viewport.frustum.descriptor[{}]",
                                             i);
            }
            return true;
        }

        // Submit a single command buffer to the graphics queue and wait for it.
        // Mirrors depth_blit_pass's pattern: lets init() do GPU-side setup even
        // when called during an active frame (host-side
        // transitionImageLayoutImmediate refuses in that case).
        [[nodiscard]] bool runOneShotGraphics(const std::function<void(VkCommandBuffer)>& record) {
            VkCommandPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pool_info.queueFamilyIndex = graphics_queue_family;
            pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            VkCommandPool pool = VK_NULL_HANDLE;
            VkResult result = vkCreateCommandPool(device, &pool_info, nullptr, &pool);
            if (result != VK_SUCCESS) {
                return reportVkFailure(
                    "vkCreateCommandPool(device, &pool_info, nullptr, &pool)",
                    result,
                    std::format("One-shot graphics command-pool creation failed (device={:#x}, queue_family={})",
                                vkHandleValue(device),
                                graphics_queue_family));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_POOL,
                                        pool,
                                        "viewport.oneshot.pool");
            VkCommandBufferAllocateInfo cb_alloc{};
            cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cb_alloc.commandPool = pool;
            cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cb_alloc.commandBufferCount = 1;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            result = vkAllocateCommandBuffers(device, &cb_alloc, &cb);
            if (result != VK_SUCCESS) {
                const std::string error = formatVkCheckFailure(
                    "vkAllocateCommandBuffers(device, &cb_alloc, &cb)",
                    result,
                    std::format("One-shot graphics command-buffer allocation failed (device={:#x}, command_pool={:#x}, requested_count=1)",
                                vkHandleValue(device),
                                vkHandleValue(pool)),
                    __FILE__,
                    __LINE__);
                vkDestroyCommandPool(device, pool, nullptr);
                return logVkFailure(error);
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_BUFFER,
                                        cb,
                                        "viewport.oneshot.command");
            VkCommandBufferBeginInfo begin{};
            begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            result = vkBeginCommandBuffer(cb, &begin);
            if (result != VK_SUCCESS) {
                const std::string error = formatVkCheckFailure(
                    "vkBeginCommandBuffer(cb, &begin)",
                    result,
                    std::format("One-shot graphics command buffer did not enter recording state (command_buffer={:#x}, command_pool={:#x})",
                                vkHandleValue(cb),
                                vkHandleValue(pool)),
                    __FILE__,
                    __LINE__);
                vkFreeCommandBuffers(device, pool, 1, &cb);
                vkDestroyCommandPool(device, pool, nullptr);
                return logVkFailure(error);
            }
            record(cb);
            result = vkEndCommandBuffer(cb);
            if (result != VK_SUCCESS) {
                const std::string error = formatVkCheckFailure(
                    "vkEndCommandBuffer(cb)",
                    result,
                    std::format("One-shot graphics command buffer did not leave recording state (command_buffer={:#x}, command_pool={:#x})",
                                vkHandleValue(cb),
                                vkHandleValue(pool)),
                    __FILE__,
                    __LINE__);
                vkFreeCommandBuffers(device, pool, 1, &cb);
                vkDestroyCommandPool(device, pool, nullptr);
                return logVkFailure(error);
            }
            VkSubmitInfo submit{};
            submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cb;
            VkFenceCreateInfo fence_info{};
            fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkFence fence = VK_NULL_HANDLE;
            result = vkCreateFence(device, &fence_info, nullptr, &fence);
            std::string error;
            bool submitted = false;
            bool wait_ready = false;
            if (result != VK_SUCCESS) {
                error = formatVkCheckFailure(
                    "vkCreateFence(device, &fence_info, nullptr, &fence)",
                    result,
                    std::format("One-shot graphics submission fence creation failed (device={:#x}, command_buffer={:#x})",
                                vkHandleValue(device),
                                vkHandleValue(cb)),
                    __FILE__,
                    __LINE__);
            } else {
                context->setDebugObjectName(VK_OBJECT_TYPE_FENCE,
                                            fence,
                                            "viewport.oneshot.fence");
                if (graphics_queue == VK_NULL_HANDLE || cb == VK_NULL_HANDLE ||
                    fence == VK_NULL_HANDLE || submit.commandBufferCount != 1 ||
                    submit.pCommandBuffers == nullptr || submit.pCommandBuffers[0] != cb) {
                    error = std::format(
                        "One-shot graphics submit requires a non-null queue, one expected command buffer, and a non-null fence (queue={:#x}, command_buffer={:#x}, fence={:#x}, command_buffer_count={}, command_buffer_array={:#x}, submitted_command_buffer={:#x}) ({}:{})",
                        vkHandleValue(graphics_queue),
                        vkHandleValue(cb),
                        vkHandleValue(fence),
                        submit.commandBufferCount,
                        reinterpret_cast<std::uintptr_t>(submit.pCommandBuffers),
                        submit.pCommandBuffers != nullptr
                            ? vkHandleValue(submit.pCommandBuffers[0])
                            : 0,
                        __FILE__,
                        __LINE__);
                } else {
                    result = lfs::rendering::vk_queue_submit_synced(graphics_queue, 1, &submit, fence);
                }
                if (error.empty() && result != VK_SUCCESS) {
                    error = formatVkCheckFailure(
                        "lfs::rendering::vk_queue_submit_synced(graphics_queue, 1, &submit, fence)",
                        result,
                        std::format("One-shot graphics submission failed (queue={:#x}, command_buffer={:#x}, command_buffer_count=1, wait_semaphore_count=0, signal_semaphore_count=0, fence={:#x})",
                                    vkHandleValue(graphics_queue),
                                    vkHandleValue(cb),
                                    vkHandleValue(fence)),
                        __FILE__,
                        __LINE__);
                } else if (error.empty()) {
                    submitted = true;
                    lfs::rendering::WaitContext wait_ctx;
                    wait_ctx.fingerprint = "pass.viewport.oneshot_wait";
                    auto wait_outcome = lfs::rendering::wait_fence_bounded(
                        device,
                        fence,
                        std::stop_token{},
                        lfs::rendering::VulkanWaitPolicy{},
                        wait_ctx);
                    if (wait_outcome.has_value() &&
                        *wait_outcome == lfs::rendering::WaitOutcome::Ready) {
                        wait_ready = true;
                    } else {
                        error = std::format(
                            "wait_fence_bounded(pass.viewport.oneshot_wait) did not reach Ready "
                            "(device={:#x}, fence={:#x}, command_buffer={:#x}): {} ({}:{})",
                            vkHandleValue(device),
                            vkHandleValue(fence),
                            vkHandleValue(cb),
                            formatWaitFailure(wait_outcome),
                            __FILE__,
                            __LINE__);
                    }
                }
            }
            // AMB-4: free one-shot resources only when never submitted or wait Ready.
            if (fence != VK_NULL_HANDLE) {
                if (!submitted || wait_ready) {
                    vkDestroyFence(device, fence, nullptr);
                } else {
                    LOG_ERROR(
                        "Vulkan: retaining viewport one-shot fence after non-Ready wait "
                        "(fence={:#x}, command_buffer={:#x})",
                        vkHandleValue(fence),
                        vkHandleValue(cb));
                }
            }
            if (!submitted || wait_ready) {
                vkFreeCommandBuffers(device, pool, 1, &cb);
                vkDestroyCommandPool(device, pool, nullptr);
            } else {
                LOG_ERROR(
                    "Vulkan: retaining viewport one-shot command pool/buffer after non-Ready wait "
                    "(pool={:#x}, command_buffer={:#x})",
                    vkHandleValue(pool),
                    vkHandleValue(cb));
            }
            if (!error.empty()) {
                return logVkFailure(std::move(error));
            }
            return true;
        }

        [[nodiscard]] bool createShapeOverlayDescriptors() {
            VkSamplerCreateInfo sampler_info{};
            sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sampler_info.magFilter = VK_FILTER_NEAREST;
            sampler_info.minFilter = VK_FILTER_NEAREST;
            sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (!vk_try_bool(
                    vkCreateSampler(device, &sampler_info, nullptr, &shape_overlay_depth_sampler),
                    "vkCreateSampler(device, &sampler_info, nullptr, &shape_overlay_depth_sampler)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay depth sampler creation failed (device={:#x}, mag_filter={}, min_filter={}, address_mode={})",
                        vkHandleValue(device),
                        static_cast<int>(sampler_info.magFilter),
                        static_cast<int>(sampler_info.minFilter),
                        static_cast<int>(sampler_info.addressModeU)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_SAMPLER,
                                        shape_overlay_depth_sampler,
                                        "viewport.shape_overlay.depth.sampler");

            // 1x1 dummy depth image bound while the real splat depth view is not
            // available. The depth_available push flag is 0 in that case so the
            // frag never samples it, but the descriptor still needs a valid view
            // in SHADER_READ_ONLY layout.
            VkImageCreateInfo img_info{};
            img_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            img_info.imageType = VK_IMAGE_TYPE_2D;
            img_info.format = VK_FORMAT_R32_SFLOAT;
            img_info.extent = {1, 1, 1};
            img_info.mipLevels = 1;
            img_info.arrayLayers = 1;
            img_info.samples = VK_SAMPLE_COUNT_1_BIT;
            img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
            img_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            img_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo alloc{};
            alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VmaAllocationInfo allocation_info{};
            if (!vk_try_bool(
                    vmaCreateImage(allocator,
                                   &img_info,
                                   &alloc,
                                   &shape_overlay_dummy_depth_image,
                                   &shape_overlay_dummy_depth_alloc,
                                   &allocation_info),
                    "vmaCreateImage(allocator, &img_info, &alloc, &shape_overlay_dummy_depth_image, &shape_overlay_dummy_depth_alloc, &allocation_info)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay dummy-depth image allocation failed (allocator={:#x}, requested_extent={}x{}, format={}, usage={:#x})",
                        reinterpret_cast<std::uintptr_t>(allocator),
                        img_info.extent.width,
                        img_info.extent.height,
                        static_cast<int>(img_info.format),
                        static_cast<std::uint32_t>(img_info.usage)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_IMAGE,
                                        shape_overlay_dummy_depth_image,
                                        "viewport.shape_overlay.depth.dummy");
            vmaSetAllocationName(allocator,
                                 shape_overlay_dummy_depth_alloc,
                                 "Viewport shape-overlay dummy depth");
            shape_overlay_dummy_depth_vram_label = "r32_float:1x1";
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                "vulkan.viewport.shape_overlay_dummy_depth",
                shape_overlay_dummy_depth_vram_label,
                static_cast<std::size_t>(allocation_info.size));
            VkImageViewCreateInfo view_info{};
            view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            view_info.image = shape_overlay_dummy_depth_image;
            view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view_info.format = VK_FORMAT_R32_SFLOAT;
            view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (!vk_try_bool(
                    vkCreateImageView(device, &view_info, nullptr, &shape_overlay_dummy_depth_view),
                    "vkCreateImageView(device, &view_info, nullptr, &shape_overlay_dummy_depth_view)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay dummy-depth image-view creation failed (device={:#x}, image={:#x}, format={}, aspect_mask={:#x})",
                        vkHandleValue(device),
                        vkHandleValue(view_info.image),
                        static_cast<int>(view_info.format),
                        static_cast<std::uint32_t>(view_info.subresourceRange.aspectMask)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_IMAGE_VIEW,
                                        shape_overlay_dummy_depth_view,
                                        "viewport.shape_overlay.depth.dummy.view");
            const bool transitioned = runOneShotGraphics([this](VkCommandBuffer cb) {
                cmdImageBarrier2(cb, shape_overlay_dummy_depth_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            });
            if (!transitioned) {
                return false;
            }

            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layout_info.bindingCount = 1;
            layout_info.pBindings = &binding;
            if (!vk_try_bool(
                    vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &shape_overlay_descriptor_layout),
                    "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &shape_overlay_descriptor_layout)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                        vkHandleValue(device),
                        layout_info.bindingCount,
                        static_cast<int>(binding.descriptorType)),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        shape_overlay_descriptor_layout,
                                        "viewport.shape_overlay.descriptor.layout");

            const auto descriptor_count = static_cast<std::uint32_t>(frame_resources.size());
            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptor_count};
            VkDescriptorPoolCreateInfo desc_pool_info{};
            desc_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            desc_pool_info.maxSets = descriptor_count;
            desc_pool_info.poolSizeCount = 1;
            desc_pool_info.pPoolSizes = &pool_size;
            if (!vk_try_bool(
                    vkCreateDescriptorPool(device, &desc_pool_info, nullptr, &shape_overlay_descriptor_pool),
                    "vkCreateDescriptorPool(device, &desc_pool_info, nullptr, &shape_overlay_descriptor_pool)",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay descriptor-pool creation failed (device={:#x}, frame_count={}, max_sets={}, descriptor_count={})",
                        vkHandleValue(device),
                        frame_resources.size(),
                        desc_pool_info.maxSets,
                        pool_size.descriptorCount),
                    std::source_location::current())) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        shape_overlay_descriptor_pool,
                                        "viewport.shape_overlay.descriptor.pool");

            std::vector<VkDescriptorSetLayout> layouts(frame_resources.size(), shape_overlay_descriptor_layout);
            std::vector<VkDescriptorSet> sets(frame_resources.size(), VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo alloc_info{};
            alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            alloc_info.descriptorPool = shape_overlay_descriptor_pool;
            alloc_info.descriptorSetCount = descriptor_count;
            alloc_info.pSetLayouts = layouts.data();
            if (!vk_try_bool(
                    vkAllocateDescriptorSets(device, &alloc_info, sets.data()),
                    "vkAllocateDescriptorSets(device, &alloc_info, sets.data())",
                    lfs::rendering::formatVulkanDiagnostic(
                        "Viewport shape-overlay descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                        vkHandleValue(device),
                        vkHandleValue(shape_overlay_descriptor_pool),
                        vkHandleValue(shape_overlay_descriptor_layout),
                        alloc_info.descriptorSetCount),
                    std::source_location::current())) {
                return false;
            }
            for (std::size_t i = 0; i < frame_resources.size(); ++i) {
                frame_resources[i].shape_overlay_descriptor_set = sets[i];
                context->setDebugObjectNamef(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                             sets[i],
                                             "viewport.shape_overlay.descriptor[{}]",
                                             i);
                bindShapeOverlayDepth(frame_resources[i], shape_overlay_dummy_depth_view);
            }
            return true;
        }

        void bindShapeOverlayDepth(FrameResources& frame, VkImageView view,
                                   const std::uint64_t binding_revision = 0) {
            if (view == VK_NULL_HANDLE) {
                view = shape_overlay_dummy_depth_view;
            }
            // A recreated depth image can reuse the same Vulkan handle.
            if (frame.bound_shape_overlay_depth_view == view &&
                frame.bound_shape_overlay_depth_revision == binding_revision) {
                return;
            }
            VkDescriptorImageInfo di{};
            di.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            di.imageView = view;
            di.sampler = shape_overlay_depth_sampler;
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = frame.shape_overlay_descriptor_set;
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &di;
            vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
            frame.bound_shape_overlay_depth_view = view;
            frame.bound_shape_overlay_depth_revision = binding_revision;
        }

        [[nodiscard]] bool createQuadBuffer() {
            if (!createBuffer(sizeof(Vertex) * 6,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              quad_buffer,
                              quad_allocation)) {
                return false;
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_BUFFER,
                                        quad_buffer,
                                        "viewport.screen_quad.vertex");
            return true;
        }

        enum class PipelineVertexLayout {
            ScreenQuad,
            PositionOnly,
            ColorOverlay,
            TexturedOverlay,
            ShapeOverlay,
            Procedural
        };

        [[nodiscard]] bool createPipeline(const std::span<const std::uint32_t> vertex_spv,
                                          const std::span<const std::uint32_t> fragment_spv,
                                          const char* label,
                                          VkDescriptorSetLayout descriptor_layout,
                                          const VkPushConstantRange* push_constant,
                                          bool enable_blend,
                                          PipelineVertexLayout vertex_layout,
                                          VkPipelineLayout& pipeline_layout,
                                          VkPipeline& pipeline,
                                          VkDescriptorSetLayout extra_descriptor_layout = VK_NULL_HANDLE,
                                          bool depth_test = false,
                                          VkFormat color_override = VK_FORMAT_UNDEFINED,
                                          VkDescriptorSetLayout third_descriptor_layout = VK_NULL_HANDLE,
                                          VkDescriptorSetLayout fourth_descriptor_layout = VK_NULL_HANDLE) {
            if (push_constant) {
                VkPhysicalDeviceProperties properties{};
                vkGetPhysicalDeviceProperties(context->physicalDevice(), &properties);
                if (push_constant->offset + push_constant->size > properties.limits.maxPushConstantsSize) {
                    LOG_ERROR("Viewport {} push constants require {} bytes, but the device supports {}",
                              label, push_constant->offset + push_constant->size,
                              properties.limits.maxPushConstantsSize);
                    return false;
                }
            }

            VkShaderModule vertex_module = lfs::vis::createShaderModule(device, vertex_spv, "Viewport");
            VkShaderModule fragment_module = lfs::vis::createShaderModule(device, fragment_spv, "Viewport");
            if (vertex_module == VK_NULL_HANDLE || fragment_module == VK_NULL_HANDLE) {
                if (vertex_module != VK_NULL_HANDLE)
                    vkDestroyShaderModule(device, vertex_module, nullptr);
                if (fragment_module != VK_NULL_HANDLE)
                    vkDestroyShaderModule(device, fragment_module, nullptr);
                LOG_ERROR("Failed to create Vulkan viewport shader modules for {}", label);
                return false;
            }

            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vertex_module;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fragment_module;
            stages[1].pName = "main";

            std::array<VkVertexInputAttributeDescription, 7> attributes{};
            VkVertexInputBindingDescription binding{};
            VkPipelineVertexInputStateCreateInfo vertex_input{};
            vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            if (vertex_layout != PipelineVertexLayout::Procedural) {
                binding.binding = 0;
                binding.stride = sizeof(Vertex);
                if (vertex_layout == PipelineVertexLayout::ColorOverlay) {
                    binding.stride = sizeof(VulkanViewportOverlayVertex);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    binding.stride = sizeof(VulkanViewportTexturedOverlayVertex);
                } else if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    binding.stride = sizeof(VulkanViewportShapeOverlayVertex);
                }
                binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
                attributes[0].location = 0;
                attributes[0].binding = 0;
                attributes[0].format = VK_FORMAT_R32G32_SFLOAT;
                if (vertex_layout == PipelineVertexLayout::ColorOverlay) {
                    attributes[0].offset = offsetof(VulkanViewportOverlayVertex, position);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    attributes[0].offset = offsetof(VulkanViewportTexturedOverlayVertex, position);
                } else if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    attributes[0].offset = offsetof(VulkanViewportShapeOverlayVertex, position);
                } else {
                    attributes[0].offset = offsetof(Vertex, position);
                }
                attributes[1].location = 1;
                attributes[1].binding = 0;
                attributes[1].format = vertex_layout == PipelineVertexLayout::ColorOverlay
                                           ? VK_FORMAT_R32G32B32A32_SFLOAT
                                           : VK_FORMAT_R32G32_SFLOAT;
                if (vertex_layout == PipelineVertexLayout::ColorOverlay) {
                    attributes[1].offset = offsetof(VulkanViewportOverlayVertex, color);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    attributes[1].offset = offsetof(VulkanViewportTexturedOverlayVertex, uv);
                } else if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    attributes[1].offset = offsetof(VulkanViewportShapeOverlayVertex, screen_position);
                } else {
                    attributes[1].offset = offsetof(Vertex, uv);
                }
                if (vertex_layout == PipelineVertexLayout::ShapeOverlay) {
                    attributes[2].location = 2;
                    attributes[2].binding = 0;
                    attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
                    attributes[2].offset = offsetof(VulkanViewportShapeOverlayVertex, p0);
                    attributes[3].location = 3;
                    attributes[3].binding = 0;
                    attributes[3].format = VK_FORMAT_R32G32_SFLOAT;
                    attributes[3].offset = offsetof(VulkanViewportShapeOverlayVertex, p1);
                    attributes[4].location = 4;
                    attributes[4].binding = 0;
                    attributes[4].format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attributes[4].offset = offsetof(VulkanViewportShapeOverlayVertex, color);
                    attributes[5].location = 5;
                    attributes[5].binding = 0;
                    attributes[5].format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    attributes[5].offset = offsetof(VulkanViewportShapeOverlayVertex, params);
                    attributes[6].location = 6;
                    attributes[6].binding = 0;
                    attributes[6].format = VK_FORMAT_R32_SFLOAT;
                    attributes[6].offset = offsetof(VulkanViewportShapeOverlayVertex, view_depth);
                } else if (vertex_layout == PipelineVertexLayout::TexturedOverlay) {
                    attributes[2].location = 2;
                    attributes[2].binding = 0;
                    attributes[2].format = VK_FORMAT_R32_SFLOAT;
                    attributes[2].offset = offsetof(VulkanViewportTexturedOverlayVertex, view_depth);
                }

                vertex_input.vertexBindingDescriptionCount = 1;
                vertex_input.pVertexBindingDescriptions = &binding;
                vertex_input.vertexAttributeDescriptionCount =
                    vertex_layout == PipelineVertexLayout::ShapeOverlay      ? 7u
                    : vertex_layout == PipelineVertexLayout::TexturedOverlay ? 3u
                    : vertex_layout == PipelineVertexLayout::PositionOnly    ? 1u
                                                                             : 2u;
                vertex_input.pVertexAttributeDescriptions = attributes.data();
            }

            VkPipelineInputAssemblyStateCreateInfo input_assembly{};
            input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

            VkPipelineViewportStateCreateInfo viewport_state{};
            viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
            viewport_state.viewportCount = 1;
            viewport_state.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo raster{};
            raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode = VK_CULL_MODE_NONE;
            raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo multisample{};
            multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
            multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo depth{};
            depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            // World-space passes opt in so geometry drawn earlier in the frame occludes
            // them. They never write depth: they are blended overlays, and occluding the
            // overlays that follow them in the same phase is not wanted.
            depth.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
            depth.depthWriteEnable = VK_FALSE;
            depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

            VkPipelineColorBlendAttachmentState blend_attachment{};
            blend_attachment.colorWriteMask =
                VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            blend_attachment.blendEnable = enable_blend ? VK_TRUE : VK_FALSE;
            blend_attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            blend_attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            blend_attachment.colorBlendOp = VK_BLEND_OP_ADD;
            blend_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            blend_attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            blend_attachment.alphaBlendOp = VK_BLEND_OP_ADD;

            VkPipelineColorBlendStateCreateInfo blend{};
            blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            blend.attachmentCount = 1;
            blend.pAttachments = &blend_attachment;

            std::array<VkDynamicState, 2> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dynamic{};
            dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size());
            dynamic.pDynamicStates = dynamic_states.data();

            VkPipelineLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            const std::array set_layouts{descriptor_layout, extra_descriptor_layout, third_descriptor_layout, fourth_descriptor_layout};
            if (descriptor_layout != VK_NULL_HANDLE && extra_descriptor_layout != VK_NULL_HANDLE) {
                layout_info.setLayoutCount = fourth_descriptor_layout ? 4 : (third_descriptor_layout ? 3 : 2);
                layout_info.pSetLayouts = set_layouts.data();
            } else if (descriptor_layout != VK_NULL_HANDLE) {
                layout_info.setLayoutCount = 1;
                layout_info.pSetLayouts = &descriptor_layout;
            }
            if (push_constant) {
                layout_info.pushConstantRangeCount = 1;
                layout_info.pPushConstantRanges = push_constant;
            }
            const VkResult layout_result =
                vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout);
            if (layout_result != VK_SUCCESS) {
                vkDestroyShaderModule(device, vertex_module, nullptr);
                vkDestroyShaderModule(device, fragment_module, nullptr);
                return reportVkFailure(
                    "vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout)",
                    layout_result,
                    std::format("Viewport pipeline-layout creation failed (label='{}', device={:#x}, descriptor_layout={:#x}, extra_descriptor_layout={:#x}, set_layout_count={}, push_constant_bytes={})",
                                label,
                                vkHandleValue(device),
                                vkHandleValue(descriptor_layout),
                                vkHandleValue(extra_descriptor_layout),
                                layout_info.setLayoutCount,
                                push_constant != nullptr ? push_constant->size : 0));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                                         pipeline_layout,
                                         "viewport.{}.pipeline.layout",
                                         label);

            VkPipelineRenderingCreateInfo rendering_info{};
            rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rendering_info.colorAttachmentCount = 1;
            rendering_info.pColorAttachmentFormats =
                color_override == VK_FORMAT_UNDEFINED ? &color_format : &color_override;
            if (color_override == VK_FORMAT_UNDEFINED) {
                rendering_info.depthAttachmentFormat = depth_stencil_format;
                rendering_info.stencilAttachmentFormat = depth_stencil_format;
            }

            VkGraphicsPipelineCreateInfo pipeline_info{};
            pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            pipeline_info.pNext = &rendering_info;
            pipeline_info.stageCount = 2;
            pipeline_info.pStages = stages;
            pipeline_info.pVertexInputState = &vertex_input;
            pipeline_info.pInputAssemblyState = &input_assembly;
            pipeline_info.pViewportState = &viewport_state;
            pipeline_info.pRasterizationState = &raster;
            pipeline_info.pMultisampleState = &multisample;
            pipeline_info.pDepthStencilState = &depth;
            pipeline_info.pColorBlendState = &blend;
            pipeline_info.pDynamicState = &dynamic;
            pipeline_info.layout = pipeline_layout;
            pipeline_info.renderPass = VK_NULL_HANDLE;
            pipeline_info.subpass = 0;

            const VkResult pipeline_result =
                vkCreateGraphicsPipelines(device, pipeline_cache, 1, &pipeline_info, nullptr, &pipeline);
            vkDestroyShaderModule(device, vertex_module, nullptr);
            vkDestroyShaderModule(device, fragment_module, nullptr);
            if (pipeline_result != VK_SUCCESS) {
                return reportVkFailure(
                    "vkCreateGraphicsPipelines(device, pipeline_cache, 1, &pipeline_info, nullptr, &pipeline)",
                    pipeline_result,
                    std::format("Viewport graphics pipeline creation failed (device={:#x}, pipeline_cache={:#x}, pipeline_layout={:#x}, color_format={}, depth_stencil_format={})",
                                vkHandleValue(device),
                                vkHandleValue(pipeline_cache),
                                vkHandleValue(pipeline_layout),
                                static_cast<int>(color_format),
                                static_cast<int>(depth_stencil_format)));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_PIPELINE,
                                         pipeline,
                                         "viewport.{}.pipeline",
                                         label);
            return true;
        }

        [[nodiscard]] bool createPipelines() {
            VkPushConstantRange grid_push{};
            grid_push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            grid_push.offset = 0;
            grid_push.size = sizeof(GridPush);
            VkPushConstantRange vignette_push{};
            vignette_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            vignette_push.offset = 0;
            vignette_push.size = sizeof(VignettePush);
            VkPushConstantRange pivot_push{};
            pivot_push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            pivot_push.offset = 0;
            pivot_push.size = sizeof(PivotPush);
            VkPushConstantRange textured_overlay_push{};
            textured_overlay_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            textured_overlay_push.offset = 0;
            textured_overlay_push.size = sizeof(TexturedOverlayPush);
            VkPushConstantRange shape_overlay_push{};
            shape_overlay_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            shape_overlay_push.offset = 0;
            shape_overlay_push.size = sizeof(ShapeOverlayPush);
            VkPushConstantRange frustum_push{};
            frustum_push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            frustum_push.offset = 0;
            frustum_push.size = sizeof(FrustumPush);
            using namespace viewport_shaders;

            VkPushConstantRange scene_push{};
            scene_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            scene_push.offset = 0;
            scene_push.size = sizeof(ScenePush);
            return createPipeline(kScreenQuadVertSpv, kSceneFragSpv, "scene",
                                  scene_descriptor_layout, &scene_push, true, PipelineVertexLayout::ScreenQuad,
                                  scene_pipeline_layout, scene_pipeline) &&
                   createPipeline(kScreenQuadVertSpv, kVignetteFragSpv, "vignette",
                                  VK_NULL_HANDLE, &vignette_push, true, PipelineVertexLayout::ScreenQuad,
                                  vignette_pipeline_layout, vignette_pipeline) &&
                   createPipeline(kGridVertSpv, kGridFragSpv, "grid",
                                  grid_descriptor_layout, &grid_push, true, PipelineVertexLayout::PositionOnly,
                                  grid_pipeline_layout, grid_pipeline, VK_NULL_HANDLE, /*depth_test=*/true) &&
                   createPipeline(kOverlayVertSpv, kOverlayFragSpv, "overlay",
                                  VK_NULL_HANDLE, nullptr, true, PipelineVertexLayout::ColorOverlay,
                                  overlay_pipeline_layout, overlay_pipeline) &&
                   createPipeline(kShapeOverlayVertSpv, kShapeOverlayFragSpv, "shape_overlay",
                                  shape_overlay_descriptor_layout, &shape_overlay_push, true,
                                  PipelineVertexLayout::ShapeOverlay,
                                  shape_overlay_pipeline_layout, shape_overlay_pipeline) &&
                   createPipeline(kTexturedOverlayVertSpv, kTexturedOverlayFragSpv, "textured_overlay",
                                  scene_descriptor_layout, &textured_overlay_push, true,
                                  PipelineVertexLayout::TexturedOverlay,
                                  textured_overlay_pipeline_layout, textured_overlay_pipeline,
                                  shape_overlay_descriptor_layout) &&
                   createPipeline(kPivotVertSpv, kPivotFragSpv, "pivot",
                                  VK_NULL_HANDLE, &pivot_push, true, PipelineVertexLayout::Procedural,
                                  pivot_pipeline_layout, pivot_pipeline) &&
                   createPipeline(kFrustumVertSpv, kShapeOverlayFragSpv, "frustum",
                                  shape_overlay_descriptor_layout, &frustum_push, true,
                                  PipelineVertexLayout::Procedural,
                                  frustum_pipeline_layout, frustum_pipeline,
                                  frustum_descriptor_layout);
        }

        [[nodiscard]] bool ensureSpatialScenePipeline() {
            if (scene_spatial_pipeline != VK_NULL_HANDLE)
                return true;
            if (scene_spatial_pipeline_failed)
                return false;
            VkPushConstantRange scene_push{};
            scene_push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            scene_push.offset = 0;
            scene_push.size = sizeof(ScenePush);
            using namespace viewport_shaders;
            if (createPipeline(kScreenQuadVertSpv,
                               kSceneSpatialFragSpv,
                               "scene_spatial",
                               scene_descriptor_layout,
                               &scene_push,
                               true,
                               PipelineVertexLayout::ScreenQuad,
                               scene_spatial_pipeline_layout,
                               scene_spatial_pipeline)) {
                return true;
            }
            if (scene_spatial_pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, scene_spatial_pipeline, nullptr);
                scene_spatial_pipeline = VK_NULL_HANDLE;
            }
            if (scene_spatial_pipeline_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, scene_spatial_pipeline_layout, nullptr);
                scene_spatial_pipeline_layout = VK_NULL_HANDLE;
            }
            scene_spatial_pipeline_failed = true;
            return false;
        }

        void updateQuadBuffer(const bool flip_y) {
            if (quad_initialized && quad_flip_y == flip_y) {
                return;
            }
            const float top_v = flip_y ? 1.0f : 0.0f;
            const float bottom_v = flip_y ? 0.0f : 1.0f;
            const std::array<Vertex, 6> vertices{{
                {{-1.0f, -1.0f}, {0.0f, top_v}},
                {{1.0f, -1.0f}, {1.0f, top_v}},
                {{1.0f, 1.0f}, {1.0f, bottom_v}},
                {{-1.0f, -1.0f}, {0.0f, top_v}},
                {{1.0f, 1.0f}, {1.0f, bottom_v}},
                {{-1.0f, 1.0f}, {0.0f, bottom_v}},
            }};
            if (writeAllocation(quad_allocation, vertices.data(), sizeof(vertices))) {
                quad_flip_y = flip_y;
                quad_initialized = true;
            }
        }

        void updateOverlayBuffer(FrameResources& frame, const VulkanViewportPassParams& params) {
            frame.overlay.count = 0;
            if (params.overlay_triangles.empty()) {
                return;
            }
            const VkBuffer previous_buffer = frame.overlay.buffer;
            if (!ensureDynamicBuffer(frame.overlay,
                                     params.overlay_triangles.size(),
                                     sizeof(VulkanViewportOverlayVertex),
                                     256,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
                return;
            }
            if (frame.overlay.buffer != previous_buffer) {
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             frame.overlay.buffer,
                                             "viewport.overlay[{}].vertex[{}]",
                                             params.frame_slot,
                                             frame.overlay.capacity);
            }
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportOverlayVertex) * params.overlay_triangles.size());
            if (!writeAllocation(frame.overlay.allocation, params.overlay_triangles.data(), bytes)) {
                return;
            }
            frame.overlay.count = static_cast<std::uint32_t>(
                std::min<std::size_t>(params.overlay_triangles.size(), std::numeric_limits<std::uint32_t>::max()));
        }

        void updateShapeOverlayBuffer(const std::vector<VulkanViewportShapeOverlayVertex>& vertices,
                                      DynamicBuffer& resource,
                                      const std::size_t frame_slot,
                                      const std::string_view label) {
            resource.count = 0;
            if (vertices.empty()) {
                return;
            }
            const VkBuffer previous_buffer = resource.buffer;
            if (!ensureDynamicBuffer(resource,
                                     vertices.size(),
                                     sizeof(VulkanViewportShapeOverlayVertex),
                                     256,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
                return;
            }
            if (resource.buffer != previous_buffer) {
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             resource.buffer,
                                             "viewport.{}[{}].vertex[{}]",
                                             label,
                                             frame_slot,
                                             resource.capacity);
            }
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportShapeOverlayVertex) * vertices.size());
            if (!writeAllocation(resource.allocation, vertices.data(), bytes)) {
                return;
            }
            resource.count = static_cast<std::uint32_t>(
                std::min<std::size_t>(vertices.size(), std::numeric_limits<std::uint32_t>::max()));
        }

        void updateTexturedOverlayBuffer(const std::vector<VulkanViewportTexturedOverlay>& overlays,
                                         const std::vector<VulkanViewportTexturedOverlayVertex>& mesh_vertices,
                                         DynamicBuffer& resource,
                                         const std::size_t frame_slot,
                                         const std::string_view label) {
            resource.count = 0;
            if (overlays.empty()) {
                return;
            }
            std::size_t vertex_count = 0;
            for (const auto& overlay : overlays) {
                if (overlay.mesh_vertex_count > 0 &&
                    static_cast<std::size_t>(overlay.mesh_vertex_offset) + overlay.mesh_vertex_count <=
                        mesh_vertices.size()) {
                    vertex_count += overlay.mesh_vertex_count;
                } else {
                    vertex_count += 6u;
                }
            }
            if (vertex_count == 0) {
                return;
            }
            const VkBuffer previous_buffer = resource.buffer;
            if (!ensureDynamicBuffer(resource,
                                     vertex_count,
                                     sizeof(VulkanViewportTexturedOverlayVertex),
                                     64,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
                return;
            }
            if (resource.buffer != previous_buffer) {
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             resource.buffer,
                                             "viewport.{}[{}].vertex[{}]",
                                             label,
                                             frame_slot,
                                             resource.capacity);
            }

            std::vector<VulkanViewportTexturedOverlayVertex> vertices;
            vertices.reserve(vertex_count);
            for (const auto& overlay : overlays) {
                if (overlay.mesh_vertex_count > 0 &&
                    static_cast<std::size_t>(overlay.mesh_vertex_offset) + overlay.mesh_vertex_count <=
                        mesh_vertices.size()) {
                    const auto begin = mesh_vertices.begin() + static_cast<std::ptrdiff_t>(overlay.mesh_vertex_offset);
                    vertices.insert(vertices.end(), begin, begin + static_cast<std::ptrdiff_t>(overlay.mesh_vertex_count));
                } else {
                    vertices.insert(vertices.end(), overlay.vertices.begin(), overlay.vertices.end());
                }
            }

            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportTexturedOverlayVertex) * vertices.size());
            if (!writeAllocation(resource.allocation, vertices.data(), bytes)) {
                return;
            }
            resource.count = static_cast<std::uint32_t>(
                std::min<std::size_t>(vertices.size(), std::numeric_limits<std::uint32_t>::max()));
        }

        void updateGridDescriptor(FrameResources& frame, const VkDeviceSize range) const {
            if (frame.grid_descriptor_set == VK_NULL_HANDLE || frame.grid_uniform.buffer == VK_NULL_HANDLE) {
                return;
            }
            VkDescriptorBufferInfo buffer_info{};
            buffer_info.buffer = frame.grid_uniform.buffer;
            buffer_info.offset = 0;
            buffer_info.range = range;
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = frame.grid_descriptor_set;
            write.dstBinding = 0;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffer_info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }

        [[nodiscard]] bool ensureGridUniformBuffer(FrameResources& frame, const std::size_t grid_count) {
            if (grid_count == 0) {
                frame.grid_uniform.count = 0;
                return true;
            }
            if (frame.grid_uniform.buffer != VK_NULL_HANDLE && frame.grid_uniform.capacity >= grid_count) {
                return true;
            }

            // The guide-panel producer emits one grid normally and two for an
            // independent split view. Reserve both slots up front so toggling
            // split view does not replace a descriptor-backed buffer mid-run.
            std::size_t capacity = 2;
            while (capacity < grid_count) {
                capacity *= 2;
            }
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(sizeof(GridUniform) * capacity);
            destroyDynamicBuffer(frame.grid_uniform);
            if (!createBuffer(bytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              frame.grid_uniform.buffer,
                              frame.grid_uniform.allocation)) {
                frame.grid_uniform = {};
                return false;
            }
            frame.grid_uniform.capacity = capacity;
            const std::size_t frame_slot = static_cast<std::size_t>(&frame - frame_resources.data());
            context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                         frame.grid_uniform.buffer,
                                         "viewport.grid[{}].uniform[{}]",
                                         frame_slot,
                                         capacity);
            updateGridDescriptor(frame, bytes);
            return true;
        }

        [[nodiscard]] static GridUniform makeGridUniform(const VulkanViewportGridOverlay& grid) {
            const glm::mat4 view_inv = glm::inverse(grid.view);
            const glm::vec3 cam_pos = glm::vec3(view_inv[3]);
            const glm::vec3 cam_right = glm::vec3(view_inv[0]);
            const glm::vec3 cam_up = glm::vec3(view_inv[1]);
            const glm::vec3 cam_forward = -glm::vec3(view_inv[2]);

            // Pixel rays across the screen, from the bottom-left corner. Directions are kept apart from
            // the origin: two far-away points subtracted in float lose the direction when zoomed out.
            glm::vec3 ray_origin = cam_pos;
            glm::vec3 ray_origin_x{0.0f};
            glm::vec3 ray_origin_y{0.0f};
            glm::vec3 ray_dir = cam_forward;
            glm::vec3 ray_dir_x{0.0f};
            glm::vec3 ray_dir_y{0.0f};
            // The grid fades out on a floor around the pivot, sized in visible half-heights there.
            constexpr float kGridFloorRadius = 3.5f;
            float pivot_half_height = 0.0f;
            if (grid.orthographic) {
                const float half_width = 1.0f / grid.projection[0][0];
                const float half_height = 1.0f / std::abs(grid.projection[1][1]);
                const glm::vec3 right_offset = cam_right * half_width;
                const glm::vec3 up_offset = cam_up * half_height;
                constexpr float kRayNear = -1000.0f;

                ray_origin = cam_pos + cam_forward * kRayNear - right_offset - up_offset;
                ray_origin_x = right_offset * 2.0f;
                ray_origin_y = up_offset * 2.0f;
                pivot_half_height = half_height;
            } else {
                const float fov_y = 2.0f * std::atan(1.0f / std::abs(grid.projection[1][1]));
                const float aspect = std::abs(grid.projection[1][1] / grid.projection[0][0]);
                const float half_height = std::tan(fov_y * 0.5f);
                const float half_width = half_height * aspect;
                const glm::vec3 right_offset = cam_right * half_width;
                const glm::vec3 up_offset = cam_up * half_height;

                ray_dir = cam_forward - right_offset - up_offset;
                ray_dir_x = right_offset * 2.0f;
                ray_dir_y = up_offset * 2.0f;
                pivot_half_height = glm::length(grid.pivot - cam_pos) * half_height;
            }

            GridUniform uniform{};
            uniform.view_projection = grid.view_projection;
            uniform.view_position_plane = glm::vec4(grid.view_position,
                                                    static_cast<float>(std::clamp(grid.plane, 0, 2)));
            uniform.opacity_ortho = glm::vec4(std::clamp(grid.opacity, 0.0f, 1.0f), grid.orthographic ? 1.0f : 0.0f,
                                              0.0f, 0.0f);
            uniform.pivot_radius = glm::vec4(grid.pivot, kGridFloorRadius * pivot_half_height);
            uniform.ray_origin = glm::vec4(ray_origin, 0.0f);
            uniform.ray_origin_x = glm::vec4(ray_origin_x, 0.0f);
            uniform.ray_origin_y = glm::vec4(ray_origin_y, 0.0f);
            uniform.ray_dir = glm::vec4(ray_dir, 0.0f);
            uniform.ray_dir_x = glm::vec4(ray_dir_x, 0.0f);
            uniform.ray_dir_y = glm::vec4(ray_dir_y, 0.0f);
            return uniform;
        }

        [[nodiscard]] static std::vector<VulkanViewportGridOverlay> collectGridOverlays(
            const VulkanViewportPassParams& params) {
            if (!params.grid_overlays.empty()) {
                return params.grid_overlays;
            }
            if (!params.grid_enabled) {
                return {};
            }
            return {VulkanViewportGridOverlay{
                .viewport_pos = params.viewport_pos,
                .viewport_size = params.viewport_size,
                .render_size = {
                    std::max(static_cast<int>(std::lround(params.viewport_size.x)), 1),
                    std::max(static_cast<int>(std::lround(params.viewport_size.y)), 1)},
                .view = params.grid_view,
                .projection = params.grid_projection,
                .view_projection = params.grid_view_projection,
                .view_position = params.grid_view_position,
                .pivot = params.grid_pivot,
                .plane = params.grid_plane,
                .opacity = params.grid_opacity,
                .orthographic = params.grid_orthographic,
            }};
        }

        void updateGridUniforms(const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const auto grids = collectGridOverlays(params);
            if (grids.empty()) {
                frame.grid_uniform.count = 0;
                return;
            }
            if (!ensureGridUniformBuffer(frame, grids.size())) {
                return;
            }

            std::vector<GridUniform> uniforms;
            uniforms.reserve(grids.size());
            for (const auto& grid : grids) {
                uniforms.push_back(makeGridUniform(grid));
            }
            if (uniforms.empty()) {
                frame.grid_uniform.count = 0;
                return;
            }

            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(GridUniform) * uniforms.size());
            if (writeAllocation(frame.grid_uniform.allocation, uniforms.data(), bytes)) {
                frame.grid_uniform.count = static_cast<std::uint32_t>(
                    std::min<std::size_t>(uniforms.size(), std::numeric_limits<std::uint32_t>::max()));
            }
        }

        void updateFrustumDescriptor(FrameResources& frame, const VkDeviceSize range) const {
            if (frame.frustum_descriptor_set == VK_NULL_HANDLE ||
                frame.frustum_instances.buffer == VK_NULL_HANDLE) {
                return;
            }
            VkDescriptorBufferInfo buffer_info{};
            buffer_info.buffer = frame.frustum_instances.buffer;
            buffer_info.offset = 0;
            buffer_info.range = range;
            VkWriteDescriptorSet write{};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = frame.frustum_descriptor_set;
            write.dstBinding = 0;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffer_info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }

        [[nodiscard]] bool ensureFrustumInstanceBuffer(FrameResources& frame, const std::size_t instance_count) {
            if (instance_count == 0) {
                frame.frustum_instances.count = 0;
                return true;
            }
            if (frame.frustum_instances.buffer != VK_NULL_HANDLE &&
                frame.frustum_instances.capacity >= instance_count) {
                return true;
            }

            std::size_t capacity = 1;
            while (capacity < instance_count) {
                capacity *= 2;
            }
            const VkDeviceSize bytes =
                static_cast<VkDeviceSize>(sizeof(VulkanViewportFrustumInstance) * capacity);
            destroyDynamicBuffer(frame.frustum_instances);
            if (!createBuffer(bytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              frame.frustum_instances.buffer,
                              frame.frustum_instances.allocation)) {
                frame.frustum_instances = {};
                return false;
            }
            frame.frustum_instances.capacity = capacity;
            const std::size_t frame_slot = static_cast<std::size_t>(&frame - frame_resources.data());
            context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                         frame.frustum_instances.buffer,
                                         "viewport.frustum[{}].instance[{}]",
                                         frame_slot,
                                         capacity);
            updateFrustumDescriptor(frame, bytes);
            return true;
        }

        void updateFrustumInstances(const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const auto& instances = frustumInstances(params);
            if (instances.empty()) {
                frame.frustum_instances.count = 0;
                return;
            }
            if (!ensureFrustumInstanceBuffer(frame, instances.size())) {
                return;
            }
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(
                sizeof(VulkanViewportFrustumInstance) * instances.size());
            if (writeAllocation(frame.frustum_instances.allocation, instances.data(), bytes)) {
                frame.frustum_instances.count = static_cast<std::uint32_t>(
                    std::min<std::size_t>(instances.size(), std::numeric_limits<std::uint32_t>::max()));
            }
        }

        void uploadSceneImage(const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            scene_image_uploader.upload(params, frame.scene_descriptor_set);
        }

        void prepare(const VulkanViewportPassParams& params) {
            if (params.scene_upscaler == SceneUpscalerBackend::Native) {
                scene_spatial_pipeline_failed = false;
            } else {
                static_cast<void>(ensureSpatialScenePipeline());
            }
            auto& frame = resourcesForFrame(params.frame_slot);
            updateQuadBuffer(params.scene_image_flip_y);
            updateGridUniforms(params);
            const auto* const frustum_overlay = params.frustum_overlay_data.get();
            const bool frustum_overlay_unchanged =
                frustum_overlay != nullptr &&
                frame.uploaded_frustum_overlay == frustum_overlay &&
                frame.uploaded_frustum_overlay_generation == frustum_overlay->generation;
            if (!frustum_overlay_unchanged) {
                updateFrustumInstances(params);
                updateTexturedOverlayBuffer(texturedOverlays(params),
                                            texturedMeshVertices(params),
                                            frame.textured_overlay,
                                            params.frame_slot,
                                            "textured_overlay");
                frame.uploaded_frustum_overlay = frustum_overlay;
                frame.uploaded_frustum_overlay_generation =
                    frustum_overlay ? frustum_overlay->generation : 0;
            }
            static const std::vector<VulkanViewportTexturedOverlayVertex> kEmptyMeshVertices;
            updateTexturedOverlayBuffer(params.ui_textured_overlays,
                                        kEmptyMeshVertices,
                                        frame.ui_textured_overlay,
                                        params.frame_slot,
                                        "ui_textured_overlay");
            updateOverlayBuffer(frame, params);
            updateShapeOverlayBuffer(params.shape_overlay_triangles,
                                     frame.shape_overlay,
                                     params.frame_slot,
                                     "shape_overlay");
            updateShapeOverlayBuffer(params.ui_shape_overlay_triangles,
                                     frame.ui_shape_overlay,
                                     params.frame_slot,
                                     "ui_shape_overlay");
            uploadSceneImage(params);

            VulkanMeshPassParams mesh_params{
                .view_projection = params.mesh_view_projection,
                .camera_position = params.mesh_camera_position,
                .camera_backward = params.mesh_camera_backward,
                .depth_view = params.mesh_depth_view,
                .depth_view_min = params.mesh_depth_view_min,
                .depth_view_max = params.mesh_depth_view_max,
                .depth_grayscale = params.mesh_depth_grayscale,
                .items = params.mesh_items,
                .panels = params.mesh_panels,
                .frame_slot = params.frame_slot,
                .draw_group_count = std::max<std::size_t>(1, params.mesh_panels.size()),
            };
            mesh_pass.prepare(*context, mesh_params);
            environment_pass.prepare(params.environment, params.frame_slot);
            prepareSplitDepth(params);
            const bool runtime_available = params.split_view.enabled
                                               ? split_view_pass.available()
                                               : scene_spatial_pipeline != VK_NULL_HANDLE;
            scene_upscaler_selection = resolveSceneUpscalerSelection(
                params.scene_upscaler, runtime_available);
            auto& profiler = lfs::diagnostics::VramProfiler::instance();
            profiler.setGauge("viewer.upscaler.requested",
                              static_cast<double>(scene_upscaler_selection.requested));
            profiler.setGauge("viewer.upscaler.effective",
                              static_cast<double>(scene_upscaler_selection.effective));
            profiler.setGauge("viewer.upscaler.fallback",
                              scene_upscaler_selection.fellBack() ? 1.0 : 0.0);
            profiler.setGauge("viewer.upscaler.runtime_ready", runtime_available ? 1.0 : 0.0);
            if (!logged_scene_upscaler_selection ||
                *logged_scene_upscaler_selection != scene_upscaler_selection) {
                if (scene_upscaler_selection.fellBack()) {
                    LOG_WARN("Scene reconstruction '{}' unavailable; using native presentation",
                             sceneUpscalerBackendId(scene_upscaler_selection.requested));
                }
                logged_scene_upscaler_selection = scene_upscaler_selection;
            }
        }

        static constexpr auto kApertureFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

        static ApertureAtlas apertureAtlas(const VkExtent2D extent, const bool separate_response) {
            // Small kernels stay pixel-accurate. Grow the wide kernels with
            // the image, keeping even cell sizes for the fast sampling pattern.
            ApertureScales scales{2, 4, 8, 16, 32, 64, std::clamp(static_cast<int>(std::lround(extent.height / 108.0)), 8, 32)};
            const double growth = std::max(1.0, extent.height / 1080.0);
            // Keep the two widest footprints in the same proportion at HD
            // and UHD. Bridge them to the fixed small bands geometrically.
            scales[3] = 2 * static_cast<int>(std::lround(8.0 * std::sqrt(growth)));
            scales[4] = 2 * static_cast<int>(std::lround(16.0 * growth));
            scales[5] = 2 * static_cast<int>(std::lround(32.0 * growth));
            uint32_t width = 0;
            for (const uint32_t scale : scales)
                width += (extent.width + scale - 1) / scale;
            const auto half_width = (extent.width + 1u) / 2u;
            const auto half_height = (extent.height + 1u) / 2u;
            // Place the two response groups side by side when that lowers the
            // largest dimension. Each group still has a near and a far row.
            const uint32_t columns = separate_response && width < 2 * half_height ? 2 : 1;
            const uint32_t rows = (separate_response ? 4u : 2u) / columns;
            return {{width * columns, half_height * rows},
                    {half_width * columns, half_height * rows},
                    columns,
                    scales};
        }

        void destroyApertureImages(const bool preserve_focus = false) {
            if (aperture_pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, std::exchange(aperture_pool, VK_NULL_HANDLE), nullptr);
            }
            focus_projection_generation = 0;
            const auto destroy = [&](ApertureImage& image) {
                if (image.view != VK_NULL_HANDLE)
                    vkDestroyImageView(device, image.view, nullptr);
                if (image.image != VK_NULL_HANDLE)
                    vmaDestroyImage(allocator, image.image, image.allocation);
                image = {};
            };
            for (auto& image : aperture_mesh)
                destroy(image);
            for (auto* image : {&aperture_source, &aperture_environment, &aperture_preview, &aperture_layers, &aperture_gather}) {
                destroy(*image);
            }
            if (!preserve_focus) {
                focus_index = -1;
                for (auto& image : focus_history)
                    destroy(image);
            }
            aperture_resources = {};
            aperture_depth_sets.clear();
        }

        bool createApertureImage(ApertureImage& image, const VkFormat format,
                                 const VkExtent2D extent, const VkImageUsageFlags usage, const bool needs_set = true) {
            VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            info.imageType = VK_IMAGE_TYPE_2D;
            info.format = format;
            info.extent = {extent.width, extent.height, 1};
            info.mipLevels = info.arrayLayers = 1;
            info.samples = VK_SAMPLE_COUNT_1_BIT;
            info.tiling = VK_IMAGE_TILING_OPTIMAL;
            info.usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT;
            VkImageFormatProperties format_limits{};
            if (vkGetPhysicalDeviceImageFormatProperties(context->physicalDevice(), info.format,
                                                         info.imageType, info.tiling, info.usage,
                                                         info.flags, &format_limits) != VK_SUCCESS ||
                extent.width > format_limits.maxExtent.width || extent.height > format_limits.maxExtent.height)
                return false;
            VmaAllocationCreateInfo alloc{};
            alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            if (vmaCreateImage(allocator, &info, &alloc, &image.image, &image.allocation, nullptr) != VK_SUCCESS)
                return false;
            VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            view.image = image.image;
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = format;
            view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(device, &view, nullptr, &image.view) != VK_SUCCESS) {
                vmaDestroyImage(allocator, image.image, image.allocation);
                image = {};
                return false;
            }
            return !needs_set || bindApertureImage(image, format);
        }

        bool bindApertureImage(ApertureImage& image, const VkFormat format) {
            VkDescriptorSetAllocateInfo sets{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            sets.descriptorPool = aperture_pool;
            sets.descriptorSetCount = 1;
            sets.pSetLayouts = &scene_descriptor_layout;
            if (vkAllocateDescriptorSets(device, &sets, &image.set) != VK_SUCCESS)
                return false;
            const VkSampler sampler = format == VK_FORMAT_R32G32B32A32_SFLOAT ? shape_overlay_depth_sampler : scene_sampler;
            const VkDescriptorImageInfo binding{sampler, image.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = image.set;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &binding;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
            return true;
        }

        bool prepareApertureMesh(const VkExtent2D extent) {
            for (std::size_t i = 0; i < aperture_mesh.size(); ++i) {
                auto& image = aperture_mesh[i];
                const auto format = i == 0 ? VK_FORMAT_R32_SFLOAT : kApertureFormat;
                if (!image.view && !createApertureImage(image, format, extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, false))
                    return false;
            }
            return true;
        }

        bool createApertureResources(const ApertureResources& request, const ApertureAtlas& atlas) {
            const auto extent = request.view;
            using viewport_shaders::kAperturePrefilterFragSpv;
            using viewport_shaders::kAperturePresentFragSpv;
            using viewport_shaders::kAperturePreviewFragSpv;
            using viewport_shaders::kScreenQuadVertSpv;
            VkFormatProperties format{};
            vkGetPhysicalDeviceFormatProperties(context->physicalDevice(), kApertureFormat, &format);
            constexpr auto required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            if (request.defocus && (format.optimalTilingFeatures & required) != required)
                return false;
            vkGetPhysicalDeviceFormatProperties(context->physicalDevice(), color_format, &format);
            constexpr auto source_required = VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
                                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            if ((format.optimalTilingFeatures & source_required) != source_required)
                return false;
            const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(AperturePush)};
            if (aperture_present_pipeline == VK_NULL_HANDLE) {
                if (!createPipeline(kScreenQuadVertSpv, kAperturePresentFragSpv, "aperture_present",
                                    scene_descriptor_layout, &push, false, PipelineVertexLayout::ScreenQuad,
                                    aperture_present_layout, aperture_present_pipeline))
                    return false;
            }
            // Lateral aberration samples the finished color image only.
            // Allocate depth, blur targets and autofocus history only for DoF.
            const auto slots = request.defocus ? static_cast<uint32_t>(frame_resources.size()) : 0u;
            const auto num_sets = request.defocus ? 7u + slots : 1u;
            const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, num_sets + 11u * slots};
            VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pool.maxSets = num_sets;
            pool.poolSizeCount = 1;
            pool.pPoolSizes = &size;
            if (vkCreateDescriptorPool(device, &pool, nullptr, &aperture_pool) != VK_SUCCESS ||
                !createApertureImage(aperture_source, color_format, extent, VK_IMAGE_USAGE_TRANSFER_DST_BIT))
                return false;
            if (!request.defocus)
                return true;
            if (aperture_depth_layout == VK_NULL_HANDLE) {
                std::array<VkDescriptorSetLayoutBinding, 12> bindings{};
                for (uint32_t i = 0; i < bindings.size(); ++i) {
                    bindings[i].binding = i;
                    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    bindings[i].descriptorCount = 1;
                    bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
                }
                VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
                info.bindingCount = static_cast<uint32_t>(bindings.size());
                info.pBindings = bindings.data();
                if (vkCreateDescriptorSetLayout(device, &info, nullptr, &aperture_depth_layout) != VK_SUCCESS)
                    return false;
            }
            const VkPushConstantRange preview_push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(AperturePreviewPush)};
            if (!autofocus_pipeline &&
                !createPipeline(kScreenQuadVertSpv, viewport_shaders::kApertureFocusFragSpv, "aperture_focus",
                                scene_descriptor_layout, &preview_push, false, PipelineVertexLayout::ScreenQuad,
                                autofocus_layout, autofocus_pipeline, aperture_depth_layout, false, VK_FORMAT_R32G32B32A32_SFLOAT))
                return false;
            if (aperture_prefilter_pipeline == VK_NULL_HANDLE) {
                if (!createPipeline(kScreenQuadVertSpv, kAperturePrefilterFragSpv, "aperture_prefilter",
                                    scene_descriptor_layout, &preview_push, false, PipelineVertexLayout::ScreenQuad,
                                    aperture_prefilter_layout, aperture_prefilter_pipeline, aperture_depth_layout,
                                    false, kApertureFormat, scene_descriptor_layout, scene_descriptor_layout))
                    return false;
            }
            if (aperture_preview_pipeline == VK_NULL_HANDLE) {
                if (!createPipeline(kScreenQuadVertSpv, kAperturePreviewFragSpv, "aperture_preview",
                                    scene_descriptor_layout, &preview_push, false, PipelineVertexLayout::ScreenQuad,
                                    aperture_preview_layout, aperture_preview_pipeline, aperture_depth_layout,
                                    false, kApertureFormat, scene_descriptor_layout, scene_descriptor_layout))
                    return false;
            }
            if (!createApertureImage(aperture_environment, color_format, extent, VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
                !createApertureImage(aperture_preview, kApertureFormat, extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
                !createApertureImage(aperture_gather, kApertureFormat, atlas.gather, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
                !createApertureImage(aperture_layers, kApertureFormat, atlas.layers, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
                return false;
            }
            // The camera's lens position survives a change of resolution.
            // Only its descriptors belong to the resolution-dependent pool.
            for (auto& image : focus_history) {
                constexpr auto focus_format = VK_FORMAT_R32G32B32A32_SFLOAT;
                if (image.view ? !bindApertureImage(image, focus_format)
                               : !createApertureImage(image, focus_format, {1, 1}, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
                    return false;
            }
            aperture_depth_sets.resize(frame_resources.size());
            const std::vector<VkDescriptorSetLayout> layouts(frame_resources.size(), aperture_depth_layout);
            VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            alloc.descriptorPool = aperture_pool;
            alloc.descriptorSetCount = static_cast<std::uint32_t>(layouts.size());
            alloc.pSetLayouts = layouts.data();
            if (vkAllocateDescriptorSets(device, &alloc, aperture_depth_sets.data()) != VK_SUCCESS)
                return false;
            return request.mesh.width == 0 || prepareApertureMesh(request.mesh);
        }

        static bool apertureHasBlendedMesh(const VulkanViewportPassParams& params) {
            return std::any_of(params.mesh_items.begin(), params.mesh_items.end(), [](const auto& item) {
                return item.mesh && std::any_of(item.mesh->materials.begin(), item.mesh->materials.end(), [](const auto& material) {
                           return material.alpha_mode == core::AlphaMode::Blend;
                       });
            });
        }

        bool supportsApertureMaterials(const VulkanViewportPassParams& params) const {
            return !apertureHasBlendedMesh(params) || mesh_pass.supportsLensTransparency();
        }

        static bool separatesApertureResponse(const VulkanViewportPassParams& params) {
            return params.aperture_ppisp_active && (params.environment.enabled || !params.mesh_items.empty());
        }

        // Atmosphere alone is already composited by the scene shaders.
        static bool needsLensFilter(const VulkanViewportPassParams& params) {
            return params.aperture_enabled && (params.aperture_radius > 0.0f || params.chromatic_shift != 0.0f);
        }

        bool prepareApertureFrame(VulkanViewportPassParams& params) {
            if (!needsLensFilter(params))
                return true;
            // A depth-only fallback after a failed splat allocation cannot
            // resolve transparent silhouettes. Keep mesh-only views valid.
            if (params.aperture_radius > 0.0f && params.aperture_splat_size.x > 0 &&
                (!params.aperture_background || !params.aperture_background_depth)) {
                params.aperture_enabled = false;
                return false;
            }
            const auto extent = params.aperture_frame->extent;
            const auto rect = toFramebufferRect(params, extent);
            const ApertureResources request{
                .view = {rect.width, rect.height},
                .mesh = params.aperture_radius > 0.0f && apertureHasBlendedMesh(params) ? extent : VkExtent2D{},
                .defocus = params.aperture_radius > 0.0f,
                .separate_response = separatesApertureResponse(params)};
            if (failed_aperture_resources == request) {
                params.aperture_enabled = false;
                return false;
            }
            failed_aperture_resources.reset();
            if (request.view.width == 0 || request.view.height == 0) {
                params.aperture_enabled = false;
                return false;
            }
            if (aperture_resources == request)
                return true;
            const auto atlas = request.defocus ? apertureAtlas(request.view, request.separate_response) : ApertureAtlas{};
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(context->physicalDevice(), &properties);
            const auto limit = properties.limits.maxImageDimension2D;
            const auto fits = [limit](VkExtent2D size) {
                return size.width <= limit && size.height <= limit;
            };
            const bool dimensions_supported = fits(request.view) && fits(request.mesh) && fits(atlas.layers) && fits(atlas.gather);
            if (dimensions_supported) {
                // A resize must not present an unfiltered frame. Wait only for
                // users of the old atlas, never on a steady-size camera move.
                if (context->retiredFrameSubmitSerial() < aperture_last_use &&
                    !context->waitForRetiredFrameSubmitSerial(aperture_last_use)) {
                    params.aperture_enabled = false;
                    return false;
                }
                destroyApertureImages(true);
                if (createApertureResources(request, atlas)) {
                    aperture_resources = request;
                    aperture_atlas = atlas;
                    return true;
                }
                destroyApertureImages(true);
            }
            failed_aperture_resources = request;
            params.aperture_enabled = false;
            LOG_WARN("Lens resources unavailable for {}x{} viewport (atlas {}x{}, image dimension limit {}, dimensions supported {})",
                     request.view.width, request.view.height, atlas.layers.width, atlas.layers.height, limit, dimensions_supported);
            return false;
        }

        float sampleFocusDepth(const glm::vec2 uv, const std::uint64_t generation) {
            if (!generation || generation != focus_projection_generation ||
                !(uv.x >= 0 && uv.x < 1 && uv.y >= 0 && uv.y < 1) ||
                aperture_last_use != context->lastSuccessfulFrameSubmitSerial())
                return -1.0f;

            // The final lens resolve carries camera depth in its unused alpha
            // channel. Read a single RGBA16F texel only on an explicit pick.
            constexpr VkDeviceSize bytes = 8;
            if (!focus_readback && !createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, focus_readback, focus_allocation))
                return -1.0f;
            const auto extent = aperture_resources.view;
            const auto image = aperture_preview.image;
            const bool copied = runOneShotGraphics([&](VkCommandBuffer cmd) {
                cmdImageBarrier2(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageOffset = {static_cast<int>(uv.x * extent.width), static_cast<int>(uv.y * extent.height), 0};
                copy.imageExtent = {1, 1, 1};
                vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, focus_readback, 1, &copy);
                cmdImageBarrier2(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            });
            void* mapped = nullptr;
            if (!copied || vmaMapMemory(allocator, focus_allocation, &mapped) != VK_SUCCESS)
                return -1.0f;
            float depth = -1.0f;
            if (vmaInvalidateAllocation(allocator, focus_allocation, 0, bytes) == VK_SUCCESS) {
                std::uint32_t pair;
                std::memcpy(&pair, static_cast<const std::byte*>(mapped) + sizeof(pair), sizeof(pair));
                depth = glm::unpackHalf2x16(pair).y;
            }
            vmaUnmapMemory(allocator, focus_allocation);
            return std::isfinite(depth) && depth > 0.0f ? depth : -1.0f;
        }

        bool recordAperture(const FramebufferRect& rect, const VulkanViewportPassParams& params) {
            const auto& frame = *params.aperture_frame;
            const VkRect2D region{{rect.x, rect.y}, {rect.width, rect.height}};
            const float near_plane = params.depth_blit.near_plane;
            const float far_plane = params.depth_blit.far_plane;
            if (rect.width == 0 || rect.height == 0 || frame.swapchain_image == VK_NULL_HANDLE)
                return false;
            if (params.aperture_radius > 0.0f &&
                (!(near_plane > 0.0f && far_plane > near_plane && std::isfinite(far_plane)) ||
                 !(params.aperture_focus_distance > 0.0f && std::isfinite(params.aperture_focus_distance)) ||
                 (params.mesh_items.empty() && !depth_blit_pass.hasDepth(params.frame_slot)) ||
                 (params.aperture_ppisp_active && (!params.aperture_ppisp_parameters || !params.aperture_raw_splats)) ||
                 (params.environment.enabled && params.aperture_background && !aperture_environment_ready)))
                return false;
            const auto cmd = frame.command_buffer;
            auto& target = aperture_preview;
            if (!context->copyActiveSceneColor(frame, region, aperture_source.image, aperture_source.layout))
                return false;
            cmdImageBarrier2(cmd, aperture_source.image, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            aperture_source.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            if (params.aperture_radius == 0.0f)
                return presentAperture(rect, params, aperture_source.set);
            const bool blended_mesh = apertureHasBlendedMesh(params);
            const bool separate_response = separatesApertureResponse(params);
            context->transitionActiveSceneDepth(frame, true);
            if (blended_mesh) {
                const auto write_attachment = [&](ApertureImage& image, const float clear) {
                    const bool first = image.layout == VK_IMAGE_LAYOUT_UNDEFINED;
                    cmdImageBarrier2(cmd, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                     image.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                     first ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                     first ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_READ_BIT,
                                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
                    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    color.imageView = image.view;
                    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    color.clearValue.color.float32[0] = clear;
                    return color;
                };
                const auto read_attachment = [&](ApertureImage& image) {
                    cmdImageBarrier2(cmd, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
                    image.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                };
                VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                depth.imageView = frame.depth_stencil_image_view;
                depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;

                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea = region;
                rendering.layerCount = 1;
                rendering.pDepthAttachment = &depth;
                rendering.pStencilAttachment = (context->depthStencilAspectMask() & VK_IMAGE_ASPECT_STENCIL_BIT) ? &depth : nullptr;

                const auto nearest = write_attachment(aperture_mesh[0], 1.0f);
                rendering.colorAttachmentCount = 1;
                rendering.pColorAttachments = &nearest;
                vkCmdBeginRendering(cmd, &rendering);
                recordMeshPass(cmd, rect, params, MeshLensPass::Nearest);
                vkCmdEndRendering(cmd);
                read_attachment(aperture_mesh[0]);

                const std::array color{write_attachment(aperture_mesh[1], 0.0f),
                                       write_attachment(aperture_mesh[2], 0.0f),
                                       write_attachment(aperture_mesh[3], 0.0f),
                                       write_attachment(aperture_mesh[4], 0.0f)};
                rendering.colorAttachmentCount = static_cast<uint32_t>(color.size());
                rendering.pColorAttachments = color.data();
                vkCmdBeginRendering(cmd, &rendering);
                recordMeshPass(cmd, rect, params, MeshLensPass::Layers);
                vkCmdEndRendering(cmd);
                for (std::size_t i = 1; i < aperture_mesh.size(); ++i)
                    read_attachment(aperture_mesh[i]);
            }
            const auto depth_set = aperture_depth_sets[params.frame_slot];
            const bool layered = params.aperture_depth_ready && params.aperture_background &&
                                 params.aperture_background_depth &&
                                 !params.depth_blit.flip_y;
            const auto splat_depth = depth_blit_pass.depthView(params.frame_slot);
            const bool compare_mesh_depth = layered && !params.mesh_items.empty() && splat_depth && params.aperture_raw_splats;
            const std::array<VkDescriptorImageInfo, 12> bindings{{
                {shape_overlay_depth_sampler, frame.sampled_depth_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
                {scene_sampler, layered ? params.aperture_background : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {shape_overlay_depth_sampler, layered ? params.aperture_background_depth : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {shape_overlay_depth_sampler, compare_mesh_depth ? splat_depth : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {scene_sampler, aperture_environment_ready ? aperture_environment.view : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {shape_overlay_depth_sampler, blended_mesh ? aperture_mesh[0].view : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {scene_sampler, blended_mesh ? aperture_mesh[1].view : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {scene_sampler, blended_mesh ? aperture_mesh[2].view : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {shape_overlay_depth_sampler, blended_mesh ? aperture_mesh[3].view : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {shape_overlay_depth_sampler, params.aperture_ppisp_active ? params.aperture_ppisp_parameters : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {scene_sampler, (params.aperture_ppisp_active || compare_mesh_depth) ? params.aperture_raw_splats : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {shape_overlay_depth_sampler, blended_mesh ? aperture_mesh[4].view : aperture_source.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            }};
            std::array<VkWriteDescriptorSet, 12> writes{};
            for (uint32_t i = 0; i < writes.size(); ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = depth_set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[i].pImageInfo = &bindings[i];
            }
            vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
            const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(
                glm::ivec2(rect.width, rect.height), params.aperture_focal_length);
            const auto layer_height = (rect.height + 1) / 2;
            AperturePreviewPush preview_push{
                {rect.x, rect.y},
                glm::ivec2(rect.width, rect.height),
                {1.0f / near_plane, 1.0f / far_plane - 1.0f / near_plane},
                1.0f / params.aperture_focus_distance,
                params.aperture_radius * fy,
                params.aperture_focus_transition,
                params.aperture_focus_falloff,
                static_cast<int>(layer_height),
                static_cast<int>(params.autofocus),
                -1.0f,
                params.dof_quality,
                layered ? params.aperture_splat_size : glm::ivec2(0),
                0,
                static_cast<int>(compare_mesh_depth),
                static_cast<int>(aperture_environment_ready),
                static_cast<int>(blended_mesh),
                static_cast<int>(params.aperture_ppisp_active),
                static_cast<int>(separate_response),
                static_cast<int>(aperture_atlas.columns),
                static_cast<int>(aperture_atlas.layers.width / aperture_atlas.columns),
                aperture_atlas.scales};
            VkDescriptorSet sets[] = {aperture_source.set, depth_set, aperture_source.set, aperture_source.set};
            bindQuad(cmd);
            const auto draw_filter = [&](ApertureImage& output, const VkExtent2D extent,
                                         const VkPipeline pipeline, const VkPipelineLayout layout,
                                         const std::uint32_t set_count) {
                const bool first_use = output.layout == VK_IMAGE_LAYOUT_UNDEFINED;
                cmdImageBarrier2(cmd, output.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                 output.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 first_use ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                 first_use ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_READ_BIT,
                                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
                VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                color.imageView = output.view;
                color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea.extent = extent;
                rendering.layerCount = 1;
                rendering.colorAttachmentCount = 1;
                rendering.pColorAttachments = &color;
                vkCmdBeginRendering(cmd, &rendering);
                bindViewport(cmd, {0, 0, extent.width, extent.height});
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, set_count, sets, 0, nullptr);
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(preview_push), &preview_push);
                vkCmdDraw(cmd, 6, 1, 0, 0);
                vkCmdEndRendering(cmd);
                cmdImageBarrier2(cmd, output.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
                output.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            };
            if (params.autofocus && offscreen && focus_index >= 0) {
                // A still captures the lens even mid-pull without advancing it.
                sets[3] = focus_history[focus_index].set;
            } else if (params.autofocus) {
                const auto now = std::chrono::steady_clock::now();
                const int next = focus_index == 0 ? 1 : 0;
                if (focus_index >= 0) {
                    const float dt = std::chrono::duration<float>(now - focus_time).count();
                    preview_push.focus_step = dt * VulkanViewportPassParams::autofocus_settle_constants / params.autofocus_settle_time;
                    sets[0] = focus_history[focus_index].set;
                }
                draw_filter(focus_history[next], {1, 1}, autofocus_pipeline, autofocus_layout, 2);
                if (!offscreen) {
                    focus_index = next;
                    focus_time = now;
                }
                sets[0] = aperture_source.set;
                sets[3] = focus_history[next].set;
            } else if (!offscreen) {
                focus_index = -1;
            }
            draw_filter(aperture_layers, aperture_atlas.layers,
                        aperture_prefilter_pipeline, aperture_prefilter_layout, 4);
            sets[2] = aperture_layers.set;
            preview_push.gather_pass = 1;
            draw_filter(aperture_gather, aperture_atlas.gather,
                        aperture_preview_pipeline, aperture_preview_layout, 4);
            preview_push.gather_pass = 0;
            sets[2] = aperture_gather.set;
            draw_filter(target, region.extent, aperture_preview_pipeline, aperture_preview_layout, 4);
            context->transitionActiveSceneDepth(frame, false);
            return presentAperture(rect, params, target.set);
        }

        bool presentAperture(const FramebufferRect& rect, const VulkanViewportPassParams& params, const VkDescriptorSet source) {
            const auto& frame = *params.aperture_frame;
            const auto cmd = frame.command_buffer;
            aperture_last_use = context->lastFrameSubmitSerial() + 1;
            if (!context->restartActiveRendering(cmd, frame))
                return false;
            bindViewport(cmd, rect);
            bindQuad(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, aperture_present_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, aperture_present_layout,
                                    0, 1, &source,
                                    0, nullptr);
            const AperturePush push{{rect.x, rect.y}, params.chromatic_shift, params.chromatic_edge_bias};
            vkCmdPushConstants(cmd, aperture_present_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            if (!offscreen && params.aperture_radius > 0.0f)
                focus_projection_generation = params.aperture_projection_generation;
            return true;
        }

        void bindViewport(VkCommandBuffer command_buffer, const FramebufferRect& rect) const {
            VkViewport viewport{};
            viewport.x = static_cast<float>(rect.x);
            viewport.y = static_cast<float>(rect.y);
            viewport.width = static_cast<float>(rect.width);
            viewport.height = static_cast<float>(rect.height);
            viewport.minDepth = 0.0f;
            viewport.maxDepth = 1.0f;
            VkRect2D scissor{};
            scissor.offset = {rect.x, rect.y};
            scissor.extent = {rect.width, rect.height};
            vkCmdSetViewport(command_buffer, 0, 1, &viewport);
            vkCmdSetScissor(command_buffer, 0, 1, &scissor);
        }

        void bindQuad(VkCommandBuffer command_buffer) const {
            const VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &quad_buffer, &offset);
        }

        void clearViewport(VkCommandBuffer command_buffer, const FramebufferRect& rect, const glm::vec3 color) const {
            VkClearAttachment attachment{};
            attachment.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            attachment.colorAttachment = 0;
            attachment.clearValue.color = VkClearColorValue{{color.r, color.g, color.b, 1.0f}};
            VkClearRect clear_rect{};
            clear_rect.rect.offset = {rect.x, rect.y};
            clear_rect.rect.extent = {rect.width, rect.height};
            clear_rect.baseArrayLayer = 0;
            clear_rect.layerCount = 1;
            vkCmdClearAttachments(command_buffer, 1, &attachment, 1, &clear_rect);
        }

        void recordGridOverlays(VkCommandBuffer command_buffer,
                                const VkExtent2D extent,
                                const VulkanViewportPassParams& params) const {
            const auto& frame = resourcesForFrame(params.frame_slot);
            LFS_VK_DEBUG_ASSERT(
                frame.grid_uniform.count > 0 && grid_pipeline != VK_NULL_HANDLE &&
                    frame.grid_descriptor_set != VK_NULL_HANDLE && frame.grid_uniform.buffer != VK_NULL_HANDLE,
                "Viewport grid pass requires uploaded uniforms, pipeline, descriptor set, and buffer (frame_slot={}, uniform_count={}, pipeline={:#x}, descriptor_set={:#x}, uniform_buffer={:#x})",
                params.frame_slot,
                frame.grid_uniform.count,
                vkHandleValue(grid_pipeline),
                vkHandleValue(frame.grid_descriptor_set),
                vkHandleValue(frame.grid_uniform.buffer));

            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, grid_pipeline);
            vkCmdBindDescriptorSets(command_buffer,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    grid_pipeline_layout,
                                    0,
                                    1,
                                    &frame.grid_descriptor_set,
                                    0,
                                    nullptr);
            const auto grids = collectGridOverlays(params);
            for (std::uint32_t i = 0;
                 i < std::min<std::uint32_t>(frame.grid_uniform.count, static_cast<std::uint32_t>(grids.size()));
                 ++i) {
                const auto& grid = grids[i];
                if (grid.viewport_size.x <= 0.0f || grid.viewport_size.y <= 0.0f ||
                    grid.render_size.x <= 0 || grid.render_size.y <= 0 ||
                    grid.opacity <= 0.0f) {
                    continue;
                }
                const FramebufferRect grid_rect = toFramebufferRect(params, grid, extent);
                if (grid_rect.width == 0 || grid_rect.height == 0) {
                    continue;
                }
                bindViewport(command_buffer, grid_rect);
                GridPush push{};
                push.grid_index = static_cast<std::int32_t>(i);
                vkCmdPushConstants(command_buffer,
                                   grid_pipeline_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(push),
                                   &push);
                vkCmdDraw(command_buffer, 6, 1, 0, 0);
            }
        }

        void recordShapeOverlays(VkCommandBuffer command_buffer,
                                 const DynamicBuffer& resource,
                                 const FrameResources& frame,
                                 const ShapeOverlayPush& push) const {
            LFS_VK_DEBUG_ASSERT(
                resource.count > 0 && resource.buffer != VK_NULL_HANDLE &&
                    shape_overlay_pipeline != VK_NULL_HANDLE,
                "Viewport shape-overlay pass requires vertices, a vertex buffer, and a pipeline (vertex_count={}, vertex_buffer={:#x}, pipeline={:#x}, descriptor_set={:#x})",
                resource.count,
                vkHandleValue(resource.buffer),
                vkHandleValue(shape_overlay_pipeline),
                vkHandleValue(frame.shape_overlay_descriptor_set));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shape_overlay_pipeline);
            if (frame.shape_overlay_descriptor_set != VK_NULL_HANDLE) {
                vkCmdBindDescriptorSets(command_buffer,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        shape_overlay_pipeline_layout,
                                        0,
                                        1,
                                        &frame.shape_overlay_descriptor_set,
                                        0,
                                        nullptr);
            }
            vkCmdPushConstants(command_buffer,
                               shape_overlay_pipeline_layout,
                               VK_SHADER_STAGE_FRAGMENT_BIT,
                               0,
                               sizeof(ShapeOverlayPush),
                               &push);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &resource.buffer, &offset);
            vkCmdDraw(command_buffer, resource.count, 1, 0, 0);
        }

        // --- Sub-pass record steps -----------------------------------------------------------
        // One method per graph pass. The graph calls these only when the pass's active() gate holds
        // and rebinds shared viewport/quad state between passes, so each asserts its precondition and
        // does not restore shared state on exit.

        [[nodiscard]] bool sceneSplitActive(const VulkanViewportPassParams& params) const {
            return resourcesForFrame(params.frame_slot).scene_split_active;
        }

        [[nodiscard]] VulkanDepthBlitPass& surfaceHoverPass(const VulkanViewportPassParams& params) {
            return sceneSplitActive(params) ? split_depth_blit_pass : depth_blit_pass;
        }

        [[nodiscard]] const VulkanDepthBlitParams* surfaceHoverDepth(const VulkanViewportPassParams& params) const {
            // Meshes can occlude the Gaussian depth used for picking.
            if (!params.surface_hover || !params.mesh_items.empty() || !std::isfinite(params.surface_hover->view_depth) ||
                params.surface_hover->view_depth <= 0.0f)
                return nullptr;
            if (params.split_view.enabled && !sceneSplitActive(params))
                return nullptr;
            const auto& panel = params.surface_hover->right_panel ? params.split_view.right : params.split_view.left;
            // Only reuse a split depth image when its UVs cover this panel directly.
            if (sceneSplitActive(params) &&
                (!panel.normalize_x_to_panel || panel.texcoord_scale != glm::vec2(1.0f) ||
                 panel.texcoord_offset != glm::vec2(0.0f)))
                return nullptr;
            const auto& depth = sceneSplitActive(params) ? panel.depth_blit : params.depth_blit;
            // The halo compares linear depths. Point Cloud mode only provides NDC depth.
            return !depth.depth_is_ndc && depth.external_image_view != VK_NULL_HANDLE ? &depth : nullptr;
        }

        void recordSurfaceHover(const ViewportRecordContext& record, const VulkanViewportPassParams& params) {
            const auto* depth = surfaceHoverDepth(params);
            if (!depth)
                return;

            const auto& hover = *params.surface_hover;
            const auto min = glm::ivec2(glm::round(hover.panel.min * params.framebuffer_scale));
            const auto max = glm::ivec2(glm::round(hover.panel.max * params.framebuffer_scale));
            if (min.x < 0 || min.y < 0 || max.x <= min.x || max.y <= min.y ||
                max.x > static_cast<int>(record.extent.width) || max.y > static_cast<int>(record.extent.height))
                return;
            const VkRect2D rect{{min.x, min.y}, {static_cast<uint32_t>(max.x - min.x), static_cast<uint32_t>(max.y - min.y)}};
            surfaceHoverPass(params).recordSurfaceHover(record.cmd, rect, *depth, params.frame_slot,
                                                        {.center = hover.center * params.framebuffer_scale,
                                                         .radius = hover.radius * params.framebuffer_scale,
                                                         .view_depth = hover.view_depth,
                                                         .color = hover.color});
        }

        void prepareSplitDepth(const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            split_view_pass.prepare(params.split_view, params.frame_slot);
            frame.scene_split_active = params.split_view.enabled && split_view_pass.ready(params.frame_slot);
            frame.use_left_mesh_depth = meshUsesLeftDepth(params, frame.scene_split_active);
            const auto& primary_depth = frame.use_left_mesh_depth
                                            ? params.split_view.left.depth_blit
                                            : params.depth_blit;
            depth_blit_pass.prepare(primary_depth, params.frame_slot);
            if (!params.mesh_items.empty() && frame.scene_split_active &&
                params.mesh_panels.size() > 1) {
                split_depth_blit_pass.prepare(params.split_view.right.depth_blit, params.frame_slot);
            } else if (frame.scene_split_active) {
                if (const auto* hover_depth = surfaceHoverDepth(params)) {
                    split_depth_blit_pass.prepare(*hover_depth, params.frame_slot);
                }
            }
        }

        struct OverlayVertexSplit {
            std::uint32_t base = 0;
            std::uint32_t post_ui = 0;
        };

        // Splits the shared overlay buffer into the world-space (pre-UI) head and the post-UI tail.
        [[nodiscard]] OverlayVertexSplit overlaySplit(const FrameResources& frame,
                                                      const VulkanViewportPassParams& params) const {
            const std::uint32_t post_ui = std::min(params.post_ui_overlay_vertex_count, frame.overlay.count);
            return {frame.overlay.count - post_ui, post_ui};
        }

        void recordEnvironmentPass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                                   const VulkanViewportPassParams& params) {
            LFS_VK_DEBUG_ASSERT(
                params.environment.enabled && environment_pass.hasTexture(params.frame_slot),
                "Viewport environment pass must be enabled and have a texture for its frame slot (frame_slot={}, enabled={}, texture_ready={})",
                params.frame_slot,
                params.environment.enabled,
                environment_pass.hasTexture(params.frame_slot));
            if (sceneSplitActive(params) && params.split_view.left.normalize_x_to_panel &&
                params.split_view.left.environment.enabled && params.split_view.right.environment.enabled) {
                for (const auto* panel : {&params.split_view.left, &params.split_view.right}) {
                    const int left = static_cast<int>(std::lround(panel->start_position * rect.width));
                    const int right = static_cast<int>(std::lround(panel->end_position * rect.width));
                    if (right > left) {
                        environment_pass.record(command_buffer,
                                                VkRect2D{{rect.x + left, rect.y},
                                                         {static_cast<std::uint32_t>(right - left),
                                                          static_cast<std::uint32_t>(rect.height)}},
                                                panel->environment, params.frame_slot);
                    }
                }
                return;
            }
            environment_pass.record(command_buffer,
                                    VkRect2D{
                                        .offset = {rect.x, rect.y},
                                        .extent = {static_cast<std::uint32_t>(rect.width),
                                                   static_cast<std::uint32_t>(rect.height)}},
                                    params.environment,
                                    params.frame_slot);

            if (!params.aperture_enabled || params.aperture_radius == 0.0f || !params.aperture_frame || !params.aperture_background)
                return;
            const auto& frame = *params.aperture_frame;
            auto& image = aperture_environment;
            const VkRect2D region{{rect.x, rect.y}, {rect.width, rect.height}};
            if (!context->copyActiveSceneColor(frame, region, image.image, image.layout))
                return;
            cmdImageBarrier2(command_buffer, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            image.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            aperture_last_use = context->lastFrameSubmitSerial() + 1;
            aperture_environment_ready = context->restartActiveRendering(command_buffer, frame);
        }

        void recordScenePass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                             const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const bool has_scene =
                scene_image_uploader.hasImage() &&
                frame.scene_descriptor_set != VK_NULL_HANDLE && scene_pipeline != VK_NULL_HANDLE;
            const bool split_active = sceneSplitActive(params);
            LFS_VK_DEBUG_ASSERT(
                split_active || has_scene,
                "Viewport scene pass requires either a ready split view or a complete scene-image binding (frame_slot={}, split_enabled={}, split_ready={}, scene_image_ready={}, descriptor_set={:#x}, pipeline={:#x})",
                params.frame_slot,
                params.split_view.enabled,
                split_active,
                scene_image_uploader.hasImage(),
                vkHandleValue(frame.scene_descriptor_set),
                vkHandleValue(scene_pipeline));
            if (split_active) {
                // content_rect arrives panel-local; lift it into framebuffer
                // coords so the shader's letterbox check matches gl_FragCoord.
                VulkanSplitViewParams adjusted = params.split_view;
                adjusted.content_rect = adjusted.contentRectAt({rect.width, rect.height});
                adjusted.content_rect.x += rect.x;
                adjusted.content_rect.y += rect.y;
                const VkRect2D panel_rect{
                    .offset = {rect.x, rect.y},
                    .extent = {static_cast<std::uint32_t>(rect.width),
                               static_cast<std::uint32_t>(rect.height)},
                };
                split_view_pass.record(command_buffer, panel_rect, adjusted, params.frame_slot);
            } else if (has_scene) {
                const bool use_spatial =
                    scene_upscaler_selection.effective == SceneUpscalerBackend::Spatial &&
                    scene_spatial_pipeline != VK_NULL_HANDLE;
                const VkPipeline selected_pipeline = use_spatial ? scene_spatial_pipeline : scene_pipeline;
                const VkPipelineLayout selected_layout =
                    use_spatial ? scene_spatial_pipeline_layout : scene_pipeline_layout;
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, selected_pipeline);
                vkCmdBindDescriptorSets(command_buffer,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        selected_layout,
                                        0,
                                        1,
                                        &frame.scene_descriptor_set,
                                        0,
                                        nullptr);
                const glm::ivec2 valid = params.scene_image_size;
                const glm::ivec2 alloc =
                    params.scene_image_alloc_size.x > 0 && params.scene_image_alloc_size.y > 0
                        ? params.scene_image_alloc_size
                        : valid;
                const ScenePush scene_push{
                    .uv_scale = outputUvScale(valid, alloc),
                    .uv_clamp_max = outputUvClampMax(valid, alloc),
                };
                vkCmdPushConstants(command_buffer,
                                   selected_layout,
                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(scene_push),
                                   &scene_push);
                const bool crop = params.scene_image_crop_to_fill && valid.x > 0 && valid.y > 0 &&
                                  rect.width > 0 && rect.height > 0;
                if (crop) {
                    // A centered viewport larger than the panel: the scissor,
                    // still the panel, cuts off what overflows.
                    const float scale = std::max(static_cast<float>(rect.width) / static_cast<float>(valid.x),
                                                 static_cast<float>(rect.height) / static_cast<float>(valid.y));
                    VkViewport viewport{};
                    viewport.width = static_cast<float>(valid.x) * scale;
                    viewport.height = static_cast<float>(valid.y) * scale;
                    viewport.x = static_cast<float>(rect.x) + (static_cast<float>(rect.width) - viewport.width) * 0.5f;
                    viewport.y = static_cast<float>(rect.y) + (static_cast<float>(rect.height) - viewport.height) * 0.5f;
                    viewport.maxDepth = 1.0f;
                    vkCmdSetViewport(command_buffer, 0, 1, &viewport);
                }
                vkCmdDraw(command_buffer, 6, 1, 0, 0);
                if (crop)
                    bindViewport(command_buffer, rect);
            }
        }

        void recordDepthBlitPass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                                 const VulkanViewportPassParams& params) {
            const bool split_active = sceneSplitActive(params);
            const auto& primary_depth = resourcesForFrame(params.frame_slot).use_left_mesh_depth
                                            ? params.split_view.left.depth_blit
                                            : params.depth_blit;
            LFS_VK_DEBUG_ASSERT(
                (!params.mesh_items.empty() || params.aperture_enabled) &&
                    (split_active
                         ? ((!params.mesh_panels.empty() && depth_blit_pass.hasDepth(params.frame_slot)) ||
                            (params.mesh_panels.size() > 1 &&
                             split_depth_blit_pass.hasDepth(params.frame_slot)))
                         : depth_blit_pass.hasDepth(params.frame_slot)),
                "Viewport depth-blit pass requires mesh items and at least one matching depth image (frame_slot={}, split_active={}, mesh_items={}, mesh_panels={}, primary_ready={}, secondary_ready={})",
                params.frame_slot,
                split_active,
                params.mesh_items.size(),
                params.mesh_panels.size(),
                depth_blit_pass.hasDepth(params.frame_slot),
                split_depth_blit_pass.hasDepth(params.frame_slot));
            if (split_active) {
                const auto panel_count = params.mesh_panels.size();
                for (std::size_t panel_index = 0; panel_index < panel_count; ++panel_index) {
                    const bool ready = panel_index == 0
                                           ? depth_blit_pass.hasDepth(params.frame_slot)
                                           : split_depth_blit_pass.hasDepth(params.frame_slot);
                    if (!ready) {
                        continue;
                    }
                    const auto& panel = params.mesh_panels[panel_index];
                    const int x0 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.start_position * static_cast<float>(rect.width))),
                        rect.x,
                        rect.x + static_cast<int>(rect.width));
                    const int x1 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.end_position * static_cast<float>(rect.width))),
                        rect.x,
                        rect.x + static_cast<int>(rect.width));
                    if (x1 <= x0) {
                        continue;
                    }
                    const VkRect2D depth_rect{
                        .offset = {x0, rect.y},
                        .extent = {static_cast<std::uint32_t>(x1 - x0),
                                   static_cast<std::uint32_t>(rect.height)},
                    };
                    if (panel_index == 0) {
                        depth_blit_pass.record(command_buffer,
                                               depth_rect,
                                               primary_depth,
                                               params.frame_slot);
                    } else {
                        split_depth_blit_pass.record(command_buffer,
                                                     depth_rect,
                                                     params.split_view.right.depth_blit,
                                                     params.frame_slot);
                    }
                }
                return;
            }
            const VkRect2D depth_rect{
                .offset = {rect.x, rect.y},
                .extent = {static_cast<std::uint32_t>(rect.width),
                           static_cast<std::uint32_t>(rect.height)},
            };
            depth_blit_pass.record(command_buffer, depth_rect, primary_depth, params.frame_slot);
        }

        void recordMeshPass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                            const VulkanViewportPassParams& params, const MeshLensPass lens_pass = MeshLensPass::None) {
            if (params.mesh_items.empty()) {
                return;
            }
            LFS_VK_DEBUG_ASSERT(
                !params.mesh_items.empty(),
                "Viewport mesh pass requires at least one mesh draw item (frame_slot={}, mesh_items={}, mesh_panels={}, split_enabled={})",
                params.frame_slot,
                params.mesh_items.size(),
                params.mesh_panels.size(),
                params.split_view.enabled);
            const bool split_active = sceneSplitActive(params);
            const bool split_mesh_panels_active = split_active && !params.mesh_panels.empty();
            VulkanMeshPassParams mesh_params{
                .haze = params.environment.haze,
                .haze_profile = params.environment.haze_profile,
                .haze_shape = params.environment.haze_shape,
                .camera_backward = params.mesh_camera_backward,
                .depth_view = params.mesh_depth_view,
                .depth_view_min = params.mesh_depth_view_min,
                .depth_view_max = params.mesh_depth_view_max,
                .depth_grayscale = params.mesh_depth_grayscale,
                .items = params.mesh_items,
                .panels = params.mesh_panels,
                .frame_slot = params.frame_slot,
                .draw_group_count = std::max<std::size_t>(1, params.mesh_panels.size()),
                .lens_pass = lens_pass,
                .lens_nearest_depth = aperture_mesh[0].view,
                .lens_depth_sampler = shape_overlay_depth_sampler,
            };
            if (split_mesh_panels_active) {
                const int rect_min_x = rect.x;
                const int rect_max_x = rect.x + static_cast<int>(rect.width);
                for (std::size_t panel_index = 0; panel_index < params.mesh_panels.size(); ++panel_index) {
                    const auto& panel = params.mesh_panels[panel_index];
                    const int x0 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.start_position * static_cast<float>(rect.width))),
                        rect_min_x,
                        rect_max_x);
                    const int x1 = std::clamp(
                        rect.x + static_cast<int>(std::lround(panel.end_position * static_cast<float>(rect.width))),
                        rect_min_x,
                        rect_max_x);
                    if (x1 <= x0) {
                        continue;
                    }
                    mesh_params.view_projection = panel.view_projection;
                    mesh_params.camera_position = panel.camera_position;
                    mesh_params.camera_backward = panel.camera_backward;
                    mesh_params.draw_group = panel_index;
                    const VkRect2D mesh_rect{
                        .offset = {x0, rect.y},
                        .extent = {static_cast<std::uint32_t>(x1 - x0),
                                   static_cast<std::uint32_t>(rect.height)},
                    };
                    if (panel.full_viewport_projection) {
                        mesh_params.scissor = mesh_rect;
                        mesh_pass.record(command_buffer,
                                         {.offset = {rect.x, rect.y},
                                          .extent = {static_cast<std::uint32_t>(rect.width),
                                                     static_cast<std::uint32_t>(rect.height)}},
                                         mesh_params);
                        mesh_params.scissor.reset();
                    } else {
                        mesh_pass.record(command_buffer, mesh_rect, mesh_params);
                    }
                }
            } else if (!split_active) {
                mesh_params.view_projection = params.mesh_view_projection;
                mesh_params.camera_position = params.mesh_camera_position;
                mesh_params.camera_backward = params.mesh_camera_backward;
                if (params.environment.equirectangular_view) {
                    glm::mat4 camera_to_world(params.environment.camera_to_world);
                    camera_to_world[3] = glm::vec4(params.mesh_camera_position, 1.0f);
                    VulkanMeshViewportPanel projection_state;
                    projection_state.view_projection = params.mesh_view_projection;
                    projection_state.view = glm::inverse(camera_to_world);
                    projection_state.projection = params.mesh_view_projection * camera_to_world;
                    projection_state.camera_position = params.mesh_camera_position;
                    projection_state.camera_backward = params.mesh_camera_backward;
                    projection_state.equirectangular = true;
                    mesh_params.panels = std::span<const VulkanMeshViewportPanel>(&projection_state, 1);
                    mesh_params.draw_group_count = 1;
                    const VkRect2D mesh_rect{
                        .offset = {rect.x, rect.y},
                        .extent = {static_cast<std::uint32_t>(rect.width),
                                   static_cast<std::uint32_t>(rect.height)},
                    };
                    mesh_pass.record(command_buffer, mesh_rect, mesh_params);
                    return;
                }
                const VkRect2D mesh_rect{
                    .offset = {rect.x, rect.y},
                    .extent = {static_cast<std::uint32_t>(rect.width),
                               static_cast<std::uint32_t>(rect.height)},
                };
                mesh_pass.record(command_buffer, mesh_rect, mesh_params);
            }
        }

        void recordTexturedOverlayPass(const ViewportRecordContext& ctx,
                                       const VulkanViewportPassParams& params,
                                       const std::vector<VulkanViewportTexturedOverlay>& overlays,
                                       const DynamicBuffer& resource,
                                       const glm::vec4& depth_params) {
            const VkCommandBuffer command_buffer = ctx.cmd;
            auto& frame = resourcesForFrame(params.frame_slot);
            LFS_VK_DEBUG_ASSERT(
                resource.count > 0 && textured_overlay_pipeline != VK_NULL_HANDLE &&
                    resource.buffer != VK_NULL_HANDLE && !overlays.empty(),
                "Viewport textured-overlay pass requires vertices, overlays, a vertex buffer, and a pipeline (frame_slot={}, vertex_count={}, overlay_count={}, vertex_buffer={:#x}, pipeline={:#x})",
                params.frame_slot,
                resource.count,
                overlays.size(),
                vkHandleValue(resource.buffer),
                vkHandleValue(textured_overlay_pipeline));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, textured_overlay_pipeline);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &resource.buffer, &offset);
            if (frame.shape_overlay_descriptor_set != VK_NULL_HANDLE) {
                vkCmdBindDescriptorSets(command_buffer,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        textured_overlay_pipeline_layout,
                                        1,
                                        1,
                                        &frame.shape_overlay_descriptor_set,
                                        0,
                                        nullptr);
            }
            const auto& mesh_vertices = texturedMeshVertices(params);
            std::uint32_t first_vertex = 0;
            for (const auto& overlay : overlays) {
                const bool valid_mesh =
                    overlay.mesh_vertex_count > 0 &&
                    static_cast<std::size_t>(overlay.mesh_vertex_offset) + overlay.mesh_vertex_count <=
                        mesh_vertices.size();
                const std::uint32_t draw_vertices = valid_mesh ? overlay.mesh_vertex_count : 6u;
                if (overlay.texture_id == 0 || first_vertex + draw_vertices > resource.count) {
                    first_vertex += draw_vertices;
                    continue;
                }
                const VkDescriptorSet descriptor_set = descriptorSetFromId(overlay.texture_id);
                if (descriptor_set == VK_NULL_HANDLE) {
                    first_vertex += draw_vertices;
                    continue;
                }
                TexturedOverlayPush push{};
                push.tint_opacity = overlay.tint_opacity;
                push.effects = overlay.effects;
                push.viewport_rect = ctx.viewport_rect_push;
                push.depth_params = depth_params;
                push.ndc_to_view_coeffs = params.depth_blit.ndc_to_view_coeffs;
                push.uv_region = glm::vec4(params.depth_blit.uv_scale,
                                           params.depth_blit.uv_clamp_max);
                vkCmdBindDescriptorSets(command_buffer,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        textured_overlay_pipeline_layout,
                                        0,
                                        1,
                                        &descriptor_set,
                                        0,
                                        nullptr);
                vkCmdPushConstants(command_buffer,
                                   textured_overlay_pipeline_layout,
                                   VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(push),
                                   &push);
                vkCmdDraw(command_buffer, draw_vertices, 1, first_vertex, 0);
                first_vertex += draw_vertices;
            }
        }

        void recordBaseOverlayPass(VkCommandBuffer command_buffer, const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const std::uint32_t overlay_vertices = overlaySplit(frame, params).base;
            LFS_VK_DEBUG_ASSERT(
                overlay_vertices > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                    frame.overlay.buffer != VK_NULL_HANDLE,
                "Viewport base-overlay pass requires vertices, a vertex buffer, and a pipeline (frame_slot={}, base_vertices={}, total_vertices={}, vertex_buffer={:#x}, pipeline={:#x})",
                params.frame_slot,
                overlay_vertices,
                frame.overlay.count,
                vkHandleValue(frame.overlay.buffer),
                vkHandleValue(overlay_pipeline));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, overlay_pipeline);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &frame.overlay.buffer, &offset);
            vkCmdDraw(command_buffer, overlay_vertices, 1, 0, 0);
        }

        void recordWorldShapePass(const ViewportRecordContext& ctx,
                                  const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const ShapeOverlayPush world_shape_overlay_push{
                .viewport_rect = ctx.viewport_rect_push,
                .params = ctx.world_depth_params_push,
                .uv_region = glm::vec4(params.depth_blit.uv_scale,
                                       params.depth_blit.uv_clamp_max),
                .ndc_to_view_coeffs = params.depth_blit.ndc_to_view_coeffs};
            recordShapeOverlays(ctx.cmd, frame.shape_overlay, frame, world_shape_overlay_push);
        }

        void recordFrustumPass(const ViewportRecordContext& ctx,
                               const VulkanViewportPassParams& params) {
            const VkCommandBuffer command_buffer = ctx.cmd;
            auto& frame = resourcesForFrame(params.frame_slot);
            LFS_VK_DEBUG_ASSERT(
                frame.frustum_instances.count > 0 && frustum_pipeline != VK_NULL_HANDLE &&
                    frame.frustum_descriptor_set != VK_NULL_HANDLE &&
                    frame.shape_overlay_descriptor_set != VK_NULL_HANDLE &&
                    frame.frustum_instances.buffer != VK_NULL_HANDLE,
                "Viewport frustum pass requires instances, pipeline, both descriptor sets, and an instance buffer (frame_slot={}, instance_count={}, batch_count={}, pipeline={:#x}, frustum_descriptor_set={:#x}, shape_descriptor_set={:#x}, instance_buffer={:#x})",
                params.frame_slot,
                frame.frustum_instances.count,
                frustumBatches(params).size(),
                vkHandleValue(frustum_pipeline),
                vkHandleValue(frame.frustum_descriptor_set),
                vkHandleValue(frame.shape_overlay_descriptor_set),
                vkHandleValue(frame.frustum_instances.buffer));
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, frustum_pipeline);
            const std::array<VkDescriptorSet, 2> sets{
                frame.shape_overlay_descriptor_set, frame.frustum_descriptor_set};
            vkCmdBindDescriptorSets(command_buffer,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    frustum_pipeline_layout,
                                    0,
                                    static_cast<std::uint32_t>(sets.size()),
                                    sets.data(),
                                    0,
                                    nullptr);
            for (const auto& batch : frustumBatches(params)) {
                if (batch.instance_count == 0 ||
                    batch.first_instance + batch.instance_count > frame.frustum_instances.count) {
                    continue;
                }
                const FramebufferRect rect =
                    toFramebufferRect(params, batch.viewport_pos, batch.viewport_size, ctx.extent);
                if (rect.width == 0 || rect.height == 0) {
                    continue;
                }
                bindViewport(command_buffer, rect);
                FrustumPush push{};
                const float projection_mode = batch.equirectangular ? 2.0f : (batch.orthographic ? 1.0f : 0.0f);
                push.viewport_rect = glm::vec4(static_cast<float>(rect.x),
                                               static_cast<float>(rect.y),
                                               static_cast<float>(rect.width),
                                               static_cast<float>(rect.height));
                push.params = glm::vec4(ctx.world_depth_params_push.x,
                                        ctx.world_depth_params_push.y,
                                        kFrustumLineThickness,
                                        projection_mode);
                push.uv_region = glm::vec4(params.depth_blit.uv_scale,
                                           params.depth_blit.uv_clamp_max);
                push.ndc_to_view_coeffs = params.depth_blit.ndc_to_view_coeffs;
                push.view = batch.view;
                push.viewport_panel = glm::vec4(batch.viewport_pos, batch.viewport_size);
                push.projection = glm::vec4(batch.render_size, batch.focal_x, batch.focal_y);
                vkCmdPushConstants(command_buffer,
                                   frustum_pipeline_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(push),
                                   &push);
                const std::uint32_t vertex_count =
                    batch.edge_count > 0 ? batch.edge_count * 6u : kFrustumVertexCount;
                vkCmdDraw(command_buffer, vertex_count, batch.instance_count, 0, batch.first_instance);
            }
        }

        void recordPivotPass(VkCommandBuffer command_buffer, const VulkanViewportPassParams& params) {
            LFS_VK_DEBUG_ASSERT(
                !params.pivot_overlays.empty() && pivot_pipeline != VK_NULL_HANDLE,
                "Viewport pivot pass requires at least one pivot and a valid pipeline (frame_slot={}, pivot_count={}, pipeline={:#x})",
                params.frame_slot,
                params.pivot_overlays.size(),
                vkHandleValue(pivot_pipeline));
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pivot_pipeline);
            for (const auto& pivot : params.pivot_overlays) {
                PivotPush push{};
                push.center_size = {
                    pivot.center_ndc.x,
                    pivot.center_ndc.y,
                    pivot.size_ndc.x,
                    pivot.size_ndc.y,
                };
                push.color_opacity = {
                    pivot.color.r,
                    pivot.color.g,
                    pivot.color.b,
                    std::clamp(pivot.opacity, 0.0f, 1.0f),
                };
                vkCmdPushConstants(command_buffer,
                                   pivot_pipeline_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0,
                                   sizeof(push),
                                   &push);
                vkCmdDraw(command_buffer, 6, 1, 0, 0);
            }
        }

        void recordVignettePass(VkCommandBuffer command_buffer, const FramebufferRect& rect,
                                const VulkanViewportPassParams& params) {
            LFS_VK_DEBUG_ASSERT(
                params.vignette_enabled && vignette_pipeline != VK_NULL_HANDLE,
                "Viewport vignette pass must be enabled and have a valid pipeline (frame_slot={}, enabled={}, pipeline={:#x}, intensity={}, radius={}, softness={})",
                params.frame_slot,
                params.vignette_enabled,
                vkHandleValue(vignette_pipeline),
                params.vignette_intensity,
                params.vignette_radius,
                params.vignette_softness);
            VignettePush push{};
            push.viewport_intensity_radius = {
                static_cast<float>(rect.width),
                static_cast<float>(rect.height),
                params.vignette_intensity,
                params.vignette_radius,
            };
            push.softness_padding = {params.vignette_softness, 0.0f, 0.0f, 0.0f};
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vignette_pipeline);
            vkCmdPushConstants(command_buffer,
                               vignette_pipeline_layout,
                               VK_SHADER_STAGE_FRAGMENT_BIT,
                               0,
                               sizeof(push),
                               &push);
            vkCmdDraw(command_buffer, 6, 1, 0, 0);
        }

        void recordUiShapePass(const ViewportRecordContext& ctx,
                               const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            // UI shapes always draw in front when depth_available is zero.
            const ShapeOverlayPush ui_shape_overlay_push{.viewport_rect = ctx.viewport_rect_push};
            recordShapeOverlays(ctx.cmd, frame.ui_shape_overlay, frame, ui_shape_overlay_push);
        }

        void recordPostUiOverlayPass(VkCommandBuffer command_buffer, const VulkanViewportPassParams& params) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const OverlayVertexSplit split = overlaySplit(frame, params);
            LFS_VK_DEBUG_ASSERT(
                split.post_ui > 0 && overlay_pipeline != VK_NULL_HANDLE &&
                    frame.overlay.buffer != VK_NULL_HANDLE,
                "Viewport post-UI overlay pass requires trailing vertices, a vertex buffer, and a pipeline (frame_slot={}, post_ui_vertices={}, base_vertices={}, total_vertices={}, vertex_buffer={:#x}, pipeline={:#x})",
                params.frame_slot,
                split.post_ui,
                split.base,
                frame.overlay.count,
                vkHandleValue(frame.overlay.buffer),
                vkHandleValue(overlay_pipeline));
            const VkDeviceSize offset = 0;
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, overlay_pipeline);
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &frame.overlay.buffer, &offset);
            vkCmdDraw(command_buffer, split.post_ui, 1, split.base, 0);
        }

        void record(VkCommandBuffer command_buffer,
                    const VkExtent2D extent,
                    const VulkanViewportPassParams& params,
                    const bool scene_only) {
            auto& frame = resourcesForFrame(params.frame_slot);
            const FramebufferRect rect = toFramebufferRect(params, extent);
            if (rect.width == 0 || rect.height == 0 || quad_buffer == VK_NULL_HANDLE) {
                return;
            }
            const ScopedNvtxRange viewport_range{"viewport_pass_graph", 0xFFECEFF1};
            const glm::vec4 viewport_rect_push{
                static_cast<float>(rect.x),
                static_cast<float>(rect.y),
                static_cast<float>(rect.width),
                static_cast<float>(rect.height)};
            const bool depth_available = depth_blit_pass.hasDepth(params.frame_slot);
            const glm::vec4 world_depth_params_push{
                depth_available ? 1.0f : 0.0f,
                params.depth_blit.flip_y ? 1.0f : 0.0f,
                0.0f, 0.0f};
            bindShapeOverlayDepth(
                frame,
                depth_available ? depth_blit_pass.depthView(params.frame_slot) : VK_NULL_HANDLE,
                depth_available ? depth_blit_pass.depthBindingRevision(params.frame_slot) : 0);

            bindViewport(command_buffer, rect);
            bindQuad(command_buffer);
            clearViewport(command_buffer, rect, params.background_color);

            ViewportRecordContext rc{};
            rc.cmd = command_buffer;
            rc.extent = extent;
            rc.rect_x = rect.x;
            rc.rect_y = rect.y;
            rc.rect_w = rect.width;
            rc.rect_h = rect.height;
            rc.depth_available = depth_available;
            rc.frame_slot = params.frame_slot;
            rc.viewport_rect_push = viewport_rect_push;
            rc.world_depth_params_push = world_depth_params_push;
            aperture_environment_ready = false;
            graph_.record(rc, params, [this, command_buffer, rect]() {
                if (!context->hasActiveRendering()) {
                    return false;
                }
                bindViewport(command_buffer, rect);
                bindQuad(command_buffer);
                return true; }, scene_only ? ViewportPhase::Geometry : ViewportPhase::UiOverlay);
        }

        void reset() {
            if (device != VK_NULL_HANDLE) {
                if (context != nullptr) {
                    if (!context->waitForSubmittedFrames()) {
                        LOG_WARN("Vulkan viewport pass shutdown could not wait for submitted frames: {}",
                                 context->lastError());
                        if (!context->deviceWaitIdle()) {
                            LOG_WARN("Vulkan viewport pass shutdown could not idle device: {}",
                                     context->lastError());
                        }
                    }
                    if (!context->waitForImmediateSubmits()) {
                        LOG_WARN("Vulkan viewport pass shutdown could not drain immediate submits: {}",
                                 context->lastError());
                    }
                }
                scene_image_uploader.shutdown();
                if (focus_readback)
                    vmaDestroyBuffer(allocator, focus_readback, focus_allocation);
                destroyApertureImages();
                if (autofocus_pipeline)
                    vkDestroyPipeline(device, autofocus_pipeline, nullptr);
                if (autofocus_layout)
                    vkDestroyPipelineLayout(device, autofocus_layout, nullptr);
                if (aperture_present_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, aperture_present_pipeline, nullptr);
                if (aperture_present_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, aperture_present_layout, nullptr);
                if (aperture_prefilter_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, aperture_prefilter_pipeline, nullptr);
                if (aperture_prefilter_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, aperture_prefilter_layout, nullptr);
                if (aperture_preview_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, aperture_preview_pipeline, nullptr);
                if (aperture_preview_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, aperture_preview_layout, nullptr);
                mesh_pass.shutdown();
                environment_pass.shutdown();
                depth_blit_pass.shutdown();
                split_depth_blit_pass.shutdown();
                split_view_pass.shutdown();
                if (scene_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, scene_pipeline, nullptr);
                if (scene_spatial_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, scene_spatial_pipeline, nullptr);
                if (vignette_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, vignette_pipeline, nullptr);
                if (grid_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, grid_pipeline, nullptr);
                if (overlay_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, overlay_pipeline, nullptr);
                if (shape_overlay_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, shape_overlay_pipeline, nullptr);
                if (textured_overlay_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, textured_overlay_pipeline, nullptr);
                if (pivot_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, pivot_pipeline, nullptr);
                if (frustum_pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, frustum_pipeline, nullptr);
                if (scene_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, scene_pipeline_layout, nullptr);
                if (scene_spatial_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, scene_spatial_pipeline_layout, nullptr);
                if (vignette_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, vignette_pipeline_layout, nullptr);
                if (grid_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, grid_pipeline_layout, nullptr);
                if (overlay_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, overlay_pipeline_layout, nullptr);
                if (shape_overlay_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, shape_overlay_pipeline_layout, nullptr);
                if (textured_overlay_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, textured_overlay_pipeline_layout, nullptr);
                if (pivot_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, pivot_pipeline_layout, nullptr);
                if (frustum_pipeline_layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device, frustum_pipeline_layout, nullptr);
                if (quad_buffer != VK_NULL_HANDLE)
                    vmaDestroyBuffer(allocator, quad_buffer, quad_allocation);
                for (auto& frame : frame_resources) {
                    destroyDynamicBuffer(frame.overlay);
                    destroyDynamicBuffer(frame.shape_overlay);
                    destroyDynamicBuffer(frame.ui_shape_overlay);
                    destroyDynamicBuffer(frame.textured_overlay);
                    destroyDynamicBuffer(frame.ui_textured_overlay);
                    destroyDynamicBuffer(frame.grid_uniform);
                    destroyDynamicBuffer(frame.frustum_instances);
                }
                if (scene_sampler != VK_NULL_HANDLE)
                    vkDestroySampler(device, scene_sampler, nullptr);
                if (scene_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, scene_descriptor_pool, nullptr);
                if (aperture_depth_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, aperture_depth_layout, nullptr);
                if (scene_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, scene_descriptor_layout, nullptr);
                if (grid_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, grid_descriptor_pool, nullptr);
                if (grid_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, grid_descriptor_layout, nullptr);
                if (frustum_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, frustum_descriptor_pool, nullptr);
                if (frustum_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, frustum_descriptor_layout, nullptr);
                if (shape_overlay_descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, shape_overlay_descriptor_pool, nullptr);
                if (shape_overlay_descriptor_layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device, shape_overlay_descriptor_layout, nullptr);
                if (shape_overlay_dummy_depth_view != VK_NULL_HANDLE)
                    vkDestroyImageView(device, shape_overlay_dummy_depth_view, nullptr);
                if (shape_overlay_dummy_depth_image != VK_NULL_HANDLE) {
                    if (!shape_overlay_dummy_depth_vram_label.empty()) {
                        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                            "vulkan.viewport.shape_overlay_dummy_depth",
                            shape_overlay_dummy_depth_vram_label,
                            0);
                    }
                    vmaDestroyImage(allocator, shape_overlay_dummy_depth_image, shape_overlay_dummy_depth_alloc);
                }
                if (shape_overlay_depth_sampler != VK_NULL_HANDLE)
                    vkDestroySampler(device, shape_overlay_depth_sampler, nullptr);
            }
            *this = {};
        }
    };

    VulkanViewportPass::VulkanViewportPass() = default;

    VulkanViewportPass::~VulkanViewportPass() {
        shutdown();
    }

    bool VulkanViewportPass::init(VulkanContext& context) {
        if (!impl_) {
            impl_ = std::make_unique<Impl>();
        }
        return impl_->init(context);
    }

    bool VulkanViewportPass::supportsApertureMaterials(const VulkanViewportPassParams& params) const {
        return impl_ && impl_->supportsApertureMaterials(params);
    }

    bool VulkanViewportPass::prepareApertureFrame(VulkanViewportPassParams& params) {
        return impl_->prepareApertureFrame(params);
    }

    void VulkanViewportPass::discardImportMesh(uint64_t mesh_id) {
        if (impl_)
            impl_->mesh_pass.discardImport(mesh_id);
    }

    void VulkanViewportPass::prepareImport(VulkanContext& context, const VulkanViewportPassParams& params,
                                           VulkanViewportPass* resident_mesh_resources) {
        std::string error;
        VulkanImportErrorScope capture(error);
        if (!init(context) || (resident_mesh_resources && !resident_mesh_resources->init(context)))
            throw std::runtime_error(error.empty() ? "Could not prepare the viewport" : error);
        if (!context.waitForSubmittedFrames())
            throw std::runtime_error("Could not finish the previous viewport work");
        {
            const auto slot = params.frame_slot;
            const VulkanMeshPassParams mesh_params{
                .view_projection = params.mesh_view_projection,
                .camera_position = params.mesh_camera_position,
                .camera_backward = params.mesh_camera_backward,
                .depth_view = params.mesh_depth_view,
                .depth_view_min = params.mesh_depth_view_min,
                .depth_view_max = params.mesh_depth_view_max,
                .depth_grayscale = params.mesh_depth_grayscale,
                .items = params.mesh_items,
                .panels = params.mesh_panels,
                .frame_slot = slot,
                .draw_group_count = std::max<size_t>(1, params.mesh_panels.size())};
            // Preparation does not write per-draw presentation uniforms. Reuse the
            // resident geometry, material textures and shadows without copying
            // them into the temporary pass. Missing uploads are retained there.
            auto& mesh_owner = resident_mesh_resources ? *resident_mesh_resources : *this;
            mesh_owner.impl_->mesh_pass.prepare(context, mesh_params);
            impl_->environment_pass.prepare(params.environment, slot);
            impl_->prepareSplitDepth(params);
            if (!error.empty())
                throw std::runtime_error(error);
            LOG_DEBUG("Prepared import viewport resources: meshes={}, frame_slot={}", params.mesh_items.size(), slot);
        }
    }

    void VulkanViewportPass::prepare(VulkanContext& context, const VulkanViewportPassParams& params) {
        if (!impl_ && !init(context)) {
            return;
        }
        impl_->prepare(params);
    }

    float VulkanViewportPass::sampleFocusDepth(const glm::vec2 uv, const std::uint64_t projection_generation) {
        return impl_ ? impl_->sampleFocusDepth(uv, projection_generation) : -1.0f;
    }

    bool VulkanViewportPass::record(VkCommandBuffer command_buffer,
                                    VkExtent2D framebuffer_extent,
                                    const VulkanViewportPassParams& params,
                                    const bool scene_only) {
        if (impl_) {
            impl_->aperture_recorded = false;
            impl_->offscreen = scene_only;
            impl_->focus_projection_generation = 0;
            if ((!params.aperture_enabled || params.aperture_radius == 0.0f) && !scene_only)
                impl_->focus_index = -1;
            if (!Impl::needsLensFilter(params) && !scene_only &&
                impl_->aperture_source.image != VK_NULL_HANDLE &&
                impl_->context->retiredFrameSubmitSerial() >= impl_->aperture_last_use) {
                impl_->destroyApertureImages();
            }
            impl_->record(command_buffer, framebuffer_extent, params, scene_only);
            return !Impl::needsLensFilter(params) || impl_->aperture_recorded;
        }
        return false;
    }

    SceneUpscalerSelection VulkanViewportPass::sceneUpscalerSelection() const {
        return impl_ ? impl_->scene_upscaler_selection : SceneUpscalerSelection{};
    }

    void VulkanViewportPass::shutdown() {
        if (impl_) {
            impl_->reset();
        }
    }

} // namespace lfs::vis
