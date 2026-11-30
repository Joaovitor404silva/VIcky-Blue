#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/spirvCleanup.h"

#include "common/threads.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvOutliner.h"
#include "graphics/shader/recompiler/ir/Serialize.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <latch>
#include <mutex>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <optional>
#include <ranges>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <xxhash.h>
#include <zstd.h>

#include "kytyShaderStoreVersion.h"

// The shader store: a header, then zstd-compressed records of everything a run created first.
// Records are only appended, so a store cut short by a crash keeps every complete record.
namespace Libs::Graphics {

namespace {

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

// Complete: every recipe of the run that wrote the store is in it (StoreComplete).
enum class Record : uint8_t { Module, GraphicsPipeline, TessellationLayout, Complete };

// Precedes each record's zstd frame.
struct Frame {
	uint32_t compressed_size = 0;
	uint32_t raw_size        = 0;
	uint64_t checksum        = 0; // XXH3 of the compressed bytes.
};

// Hash of the recompiler and pipeline sources (shader_store_version.cmake): it changes with
// any change to how records are encoded or what they hold, and not with unrelated rebuilds.
uint64_t BuildStamp() {
	return KYTY_SHADER_STORE_VERSION;
}

// What every record depends on besides its own fields; empty when the build is unknown.
std::vector<uint8_t> StoreHeader(const GraphicContext& graphics) {
	const auto stamp = BuildStamp();
	if (stamp == 0) {
		return {};
	}
	Writer header;
	IoAll(header, stamp, SpirvProfile(graphics),
	      graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize);
	// Modules cleaned differently are not mixed: a store of another mode is rebuilt. Off adds
	// nothing.
	if (const auto cleanup = SpirvCleanupMode(); cleanup != SpirvCleanup::Off) {
		IoAll(header, static_cast<uint32_t>(cleanup));
	}
	// The same for outlining. The value is not a cleanup mode, so the two cannot be confused.
	if (ShaderRecompiler::Spirv::SpirvOutliningEnabled()) {
		IoAll(header, uint32_t {0x4f55544cu});
	}
	return std::move(header.bytes);
}

// Record fields, shared by writing and reading.
template <class S, class Key> void IoKey(S& io, Key& key) {
	auto& [stage, hash, user_data_count, static_state] = key;
	IoAll(io, stage, hash, user_data_count, static_state);
}

template <class S, class Module> void IoModule(S& io, Module& stage) {
	// The handle comes from the SPIR-V; stored programs have no function code.
	auto& [id, handle, info, specialization, function_code, rect_parameters, mesh_task] = stage;
	IoAll(io, id, info, specialization, rect_parameters, mesh_task);
}

// Warm-up runs before the title, so it can take all but one hardware thread.
// KYTY_WARMUP_THREADS=<1..64> overrides it, for instance to limit memory use.
size_t WarmUpThreads() {
	if (const char* text = std::getenv("KYTY_WARMUP_THREADS"); text != nullptr) {
		const auto requested = std::strtoul(text, nullptr, 10);
		if (requested >= 1u && requested <= 64u) return requested;
	}
	const auto hardware = std::thread::hardware_concurrency();
	return hardware > 2u ? hardware - 1u : 1u;
}

void SeedBufferLayoutClasses(ShaderRecompiler::IR::ResourceSpecialization&       target,
                             const ShaderRecompiler::IR::ResourceSpecialization& source) {
	if (source.buffer_layout_classes.empty()) return;
	auto& classes = target.buffer_layout_classes;
	classes.insert(classes.end(), source.buffer_layout_classes.begin(),
	               source.buffer_layout_classes.end());
	std::ranges::sort(classes);
	classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
}

// Takes the next frame off `records`, decompressed into `raw` unless that is null. False, with
// `records` unchanged, when the frame is cut short or damaged.
bool NextFrame(std::span<const uint8_t>& records, std::vector<uint8_t>* raw) {
	Frame frame;
	if (records.size() < sizeof(frame)) {
		return false;
	}
	std::memcpy(&frame, records.data(), sizeof(frame));
	if (records.size() - sizeof(frame) < frame.compressed_size) {
		return false;
	}
	const auto compressed = records.subspan(sizeof(frame), frame.compressed_size);
	if (XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size) {
		return false;
	}
	if (raw != nullptr) {
		raw->resize(frame.raw_size);
		if (ZSTD_decompress(raw->data(), raw->size(), compressed.data(), compressed.size()) !=
		    raw->size()) {
			return false;
		}
	}
	records = records.subspan(sizeof(frame) + compressed.size());
	return true;
}

std::vector<uint8_t> ReadWholeFile(const std::filesystem::path& path) {
	std::vector<uint8_t> bytes;
	if (Common::File file;
	    Common::File::IsFileExisting(path) && file.Open(path, Common::File::Mode::Read)) {
		bytes.resize(file.Size());
		uint32_t read = 0;
		file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
		bytes.resize(read);
	}
	return bytes;
}

bool TraceCachedComputeSpirv(const char* phase, ShaderType stage, uint64_t shader_hash,
                             uint64_t module_id, std::span<const uint32_t> spirv) {
	const char* folder = std::getenv("KYTY_PIPELINE_TRACE_CACHED");
	if (folder == nullptr || folder[0] == '\0' || stage != ShaderType::Compute || spirv.empty()) {
		return false;
	}
	const char* hash_text = std::getenv("KYTY_PIPELINE_TRACE_HASH");
	if (hash_text != nullptr && std::strtoull(hash_text, nullptr, 0) != shader_hash) return false;
	const auto path = std::filesystem::u8path(folder) /
	                  fmt::format("CS_{}_{}_{:016x}_{:016x}.spv", phase,
	                              static_cast<uint64_t>(spirv.size()), shader_hash, module_id);
	if (!Common::File::CreateDirectories(path.parent_path())) return false;
	Common::File file(path);
	if (!file.IsInvalid()) file.Write(spirv.data(), static_cast<uint32_t>(spirv.size_bytes()));
	return true;
}

// The recipes keep each module's inputs: the stage's code and input info, the resource
// specialization and the push-data window. Unlike the store they do not depend on the recompiler
// build, only on their own encoding, so a store of another build can be rebuilt from them.
// Bump RecipeFormatVersion when that encoding, or a type it copies as bytes, changes meaning.
constexpr uint32_t RecipeMagic         = 0x4352594bu; // "KYRC"
constexpr uint32_t RecipeFormatVersion = 1u;

std::vector<uint8_t> RecipeHeader() {
	Writer header;
	IoAll(header, RecipeMagic, RecipeFormatVersion,
	      static_cast<uint32_t>(sizeof(ShaderVertexInputInfo)),
	      static_cast<uint32_t>(sizeof(ShaderPixelInputInfo)),
	      static_cast<uint32_t>(sizeof(ShaderComputeInputInfo)),
	      static_cast<uint32_t>(sizeof(GraphicsPipelineKey)),
	      static_cast<uint32_t>(sizeof(ShaderTessellationInputInfo)));
	return std::move(header.bytes);
}

// A stage's input info as bytes, without its runtime pointers.
template <class Info> std::vector<uint8_t> InputInfoBytes(const Info& info) {
	static_assert(std::is_trivially_copyable_v<Info>);
	Info copy  = info;
	copy.stage = {};
	std::vector<uint8_t> bytes(sizeof(Info));
	std::memcpy(bytes.data(), &copy, sizeof(Info));
	return bytes;
}

template <class Info> bool InputInfoFromBytes(std::span<const uint8_t> bytes, Info& info) {
	static_assert(std::is_trivially_copyable_v<Info>);
	if (bytes.size() != sizeof(Info)) return false;
	std::memcpy(&info, bytes.data(), sizeof(Info));
	return true;
}

} // namespace

void ShaderStoreWriter::Open(const std::filesystem::path& path, std::span<const uint8_t> header,
                             uint64_t kept) {
	Common::File::CreateDirectories(path.parent_path());
	if (kept == 0) {
		if (m_file.Create(path)) {
			m_file.Write(header.data(), static_cast<uint32_t>(header.size()));
		}
	} else if (m_file.Open(path, Common::File::Mode::ReadWrite)) {
		m_file.Truncate(kept);
		m_file.Seek(kept);
	}
}

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		std::unique_lock lock(m_mutex);
		// Once stop is requested the wait returns false only when the queue is empty.
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			const auto job = std::move(m_jobs.front());
			m_jobs.pop();
			lock.unlock();
			job();
			lock.lock();
		}
	});
}

void ShaderStoreWriter::Append(std::vector<uint8_t>&& record) {
	Post([this, record = std::move(record)] {
		std::vector<uint8_t> bytes(sizeof(Frame) + ZSTD_compressBound(record.size()));
		const auto size = ZSTD_compress(bytes.data() + sizeof(Frame), bytes.size() - sizeof(Frame),
		                                record.data(), record.size(), 3);
		EXIT_IF(ZSTD_isError(size));
		const Frame frame {.compressed_size = static_cast<uint32_t>(size),
		                   .raw_size        = static_cast<uint32_t>(record.size()),
		                   .checksum        = XXH3_64bits(bytes.data() + sizeof(Frame), size)};
		std::memcpy(bytes.data(), &frame, sizeof(frame));
		// A failed write leaves a partial record; the next run drops it and everything after it.
		m_file.Write(bytes.data(), static_cast<uint32_t>(sizeof(Frame) + size));
	});
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push(std::move(job));
	}
	m_ready.notify_one();
}

struct PipelineCache::Recipe {
	ProgramKey                                   key;
	uint64_t                                     id = 0;
	std::vector<uint8_t>                         input;
	uint32_t                                     wave_size       = 64;
	uint32_t                                     user_data_base  = 0;
	uint32_t                                     user_data_count = 0;
	std::vector<uint32_t>                        code;
	std::vector<uint32_t>                        back_code;
	ShaderRecompiler::IR::PushData::Window       push_data;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	uint32_t                                     min_candidates = 0;
	std::vector<uint32_t>                        slots;
};

struct PipelineCache::RecipeBuilt {
	ShaderRecompiler::IR::ResourcePlan plan;
	BuiltModule                        module;
};

// Background rebuild of a stale or unfinished store, in the order the title first used things.
// Each recipe is claimed once, by a worker or by the render thread when it needs that program
// first, so no module is compiled twice and none is waited for longer than its own build. A
// recorded graphics pipeline is built as soon as its last stage module is, not after all modules.
struct PipelineCache::RecipeWarmup {
	enum class State : uint8_t { Queued, Building, Done, Adopted };
	struct Item {
		Recipe recipe;
		State  state = State::Queued;
		// Written once, before Done; then `built` is the render thread's, and `module` is read
		// by graphics builds of the workers.
		std::optional<RecipeBuilt>  built;
		std::optional<ShaderModule> module;
		Pipeline                    compute; // Built by the worker that built the module.
		std::vector<uint32_t>       dependents; // Graphics pipelines waiting for this module.
		bool                        urgent = false; // In `urgent`.
	};
	// Taken: the render thread builds it itself. Dead: a stage failed to build.
	enum class GraphicsState : uint8_t { Waiting, Ready, Building, Done, Taken, Dead };
	struct Graphics {
		GraphicsPipelineKey    key;
		std::array<int32_t, 4> items {-1, -1, -1, -1}; // Stage items; -1: none or `loaded`.
		uint32_t               missing = 0;
		GraphicsState          state   = GraphicsState::Waiting;
	};
	struct KeyItems {
		std::vector<uint32_t> items;
		bool                  taken = false; // All adopted; only the render thread uses it.
	};
	struct GraphicsBuilt {
		GraphicsPipelineKey key;
		Pipeline            pipeline; // Null when the build failed.
	};

	// Immutable once the workers start.
	std::vector<Item>                                                           items;
	std::vector<Graphics>                                                       graphics;
	std::unordered_map<ProgramKey, KeyItems, ProgramKeyHash> by_key;
	std::unordered_map<GraphicsPipelineKey, uint32_t, GraphicsPipelineKeyHash> graphics_index;
	std::unordered_map<uint64_t, uint32_t>                                      by_id;
	// Stages the store already had, copied: the program cache's own may move.
	std::unordered_map<uint64_t, ShaderModule> loaded;
	size_t compute_items = 0; // Items before it are compute ones.

	// Under `mutex`: item and graphics states, and everything below but `pending`.
	std::mutex                 mutex;
	std::condition_variable    changed;
	size_t                     next      = 0; // Items before it are not Queued.
	size_t                     in_flight = 0; // Items Building.
	size_t                     workers_left = 0;
	std::deque<uint32_t>       ready_graphics;
	std::deque<uint32_t>       urgent; // Items a skipped dispatch needs: built before the others.
	std::vector<uint32_t>      finished; // Done, not adopted.
	std::vector<GraphicsBuilt> finished_graphics;
	size_t                     adopted        = 0;
	size_t                     built          = 0;
	size_t                     skipped        = 0;
	size_t                     graphics_built = 0;
	bool                       stop           = false;
	// What the render thread has to take, read without the lock: finished items and pipelines,
	// plus one when the last worker ends.
	std::atomic<size_t> pending {0};
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	std::vector<std::thread>              workers;

	// Marks item `i` Done and releases the graphics pipelines that waited only for it. Locked.
	void Finish(uint32_t i, std::optional<RecipeBuilt> result, Pipeline compute) {
		{
			std::lock_guard lock(mutex);
			auto& item = items[i];
			if (result) {
				item.module = result->module.module;
				item.built  = std::move(result);
				built++;
			} else {
				skipped++;
			}
			item.compute = compute;
			item.state   = State::Done;
			in_flight--;
			finished.push_back(i);
			pending.fetch_add(1, std::memory_order_release);
			for (const auto d: item.dependents) {
				auto& g = graphics[d];
				if (g.state != GraphicsState::Waiting) continue;
				if (!item.module) {
					g.state = GraphicsState::Dead;
				} else if (--g.missing == 0) {
					g.state = GraphicsState::Ready;
					ready_graphics.push_back(d);
				}
			}
		}
		changed.notify_all();
	}

	// The stage modules of graphics pipeline `g`, all built.
	std::array<const ShaderModule*, 4> Stages(uint32_t g) const {
		std::array<const ShaderModule*, 4> stages {};
		const auto&                        entry = graphics[g];
		for (size_t s = 0; s < stages.size(); s++) {
			if (entry.items[s] >= 0) {
				stages[s] = &*items[entry.items[s]].module;
			} else if (entry.key.stage_ids[s] != 0) {
				stages[s] = &loaded.at(entry.key.stage_ids[s]);
			}
		}
		return stages;
	}
};

void PipelineCache::WarmUp(const std::filesystem::path& path) {
	if (path.empty()) {
		return;
	}
	const auto header = StoreHeader(m_graphics);
	if (header.empty()) {
		return;
	}
	const auto start = std::chrono::steady_clock::now();
	const auto bytes = ReadWholeFile(path);
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: compiling shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
	    Common::PathToString(path), static_cast<double>(bytes.size()) / 1'000'000.0,
	    WarmUpThreads()));
	auto       records = std::span<const uint8_t>(bytes);
	m_store_complete   = false;
	const bool reusable =
	    records.size() >= header.size() && std::ranges::equal(records.first(header.size()), header);
	if (reusable) {
		records = records.subspan(header.size());
		while (LoadRecord(records)) {
		}
	}
	// A damaged record ends the store; the records before it stay.
	m_store.Open(path, header, reusable ? bytes.size() - records.size() : 0);
	// A store missing recipes (stale, or left by a run that ended before its rebuild did) has
	// them rebuilt. Fast startup does that in the background while the title runs, and a program
	// the title needs first is built (or waited for) at that moment. The cache builder and a
	// targeted trace still rebuild the full set before the title runs.
	const bool rebuild    = !reusable || !m_store_complete;
	const bool background = m_fast_build && !Config::BuildShaderCache() &&
	                        std::getenv("KYTY_PIPELINE_TRACE_HASH") == nullptr;
	const auto recipes    = OpenRecipes(path, rebuild);
	std::vector<Recipe>              pending;
	std::vector<GraphicsPipelineKey> pending_graphics;
	size_t                           parse_skipped = 0;
	if (rebuild && background) {
		pending = ParseRecipes(recipes, 0, parse_skipped, &pending_graphics);
	} else if (rebuild && !recipes.empty()) {
		RebuildFromRecipes(recipes);
	} else if (rebuild) {
		StoreComplete();
	}

	const auto modules = MapModules();
	const auto first_build = FirstBuild();
	std::vector<Common::UniqueFunction<void>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node, first_build] {
			CreateGraphicsPipeline(node.second, node.first, modules, first_build);
		});
	}
	// A compute pipeline depends only on its module.
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			jobs.emplace_back([this, module, first_build,
			                   &pipeline = m_compute_pipelines[module->id]] {
				CreatePipelineInternal(m_graphics, pipeline, *module, m_driver_caches, first_build);
			});
		}
	}
	Common::ParallelFor(jobs.size(), WarmUpThreads(), [&](size_t i) { jobs[i](); });
	// A key with a stage missing from the store keeps no pipeline.
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (first_build == PipelineBuild::Fast) {
		for (auto& [key, pipeline]: m_graphics_pipelines) {
			if (!pipeline.unoptimized) continue;
			auto copies = std::make_shared<std::array<std::optional<ShaderModule>, 4>>();
			for (size_t i = 0; i < copies->size(); i++) {
				const auto found = modules.find(key.stage_ids[i]);
				if (found != modules.end() && found->second != nullptr) {
					(*copies)[i] = *found->second;
				}
			}
			QueueOptimized(pipeline, [this, key, copies](Pipeline& layouts) {
				std::array<const ShaderModule*, 4> stages {};
				for (size_t i = 0; i < stages.size(); i++) {
					if ((*copies)[i]) stages[i] = &*(*copies)[i];
				}
				CreatePipelineInternal(m_graphics, layouts, key, stages, m_driver_caches, PipelineBuild::Optimize);
			});
		}
		for (auto& [id, pipeline]: m_compute_pipelines) {
			if (!pipeline.unoptimized) continue;
			const auto found = modules.find(id);
			if (found == modules.end() || found->second == nullptr) continue;
			auto module = std::make_shared<ShaderModule>(*found->second);
			QueueOptimized(pipeline, [this, module](Pipeline& layouts) {
				CreatePipelineInternal(m_graphics, layouts, *module, m_driver_caches, PipelineBuild::Optimize);
			});
		}
	}
	if (!m_graphics_pipelines.empty() || !m_compute_pipelines.empty()) {
		CheckpointDriverCache();
	}
	if (rebuild && background) {
		// What the store already has is not built again.
		std::erase_if(pending, [&](const Recipe& recipe) { return modules.contains(recipe.id); });
		std::erase_if(pending_graphics, [&](const GraphicsPipelineKey& key) {
			return m_graphics_pipelines.contains(key);
		});
		StartRecipeWarmup(std::move(pending), std::move(pending_graphics), modules, parse_skipped);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loaded {} programs, {} modules, {} pipelines in {} ms\n",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
}

bool PipelineCache::LoadRecord(std::span<const uint8_t>& records) {
	auto                 rest = records;
	std::vector<uint8_t> raw;
	if (!NextFrame(rest, &raw)) {
		return false;
	}
	Reader     reader {raw};
	auto       type     = Record::Module;
	const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
	IoAll(reader, type);
	switch (type) {
		case Record::Module: {
			ProgramKey            key;
			std::vector<uint8_t>  plan;
			ShaderModule          module;
			std::vector<uint32_t> spirv;
			IoKey(reader, key);
			IoAll(reader, plan);
			IoModule(reader, module);
			IoAll(reader, spirv);
			if (!complete()) {
				return false;
			}
			if (TraceCachedComputeSpirv("before", key.stage, key.hash, module.id, spirv)) {
				CleanupSpirv(spirv, SpirvCleanupMode());
				TraceCachedComputeSpirv("after", key.stage, key.hash, module.id, spirv);
			}
			const auto [program, inserted] = m_program_cache.try_emplace(std::move(key));
			if (inserted &&
			    !ShaderRecompiler::IR::LoadResourcePlan(plan, program->second.resource_plan)) {
				m_program_cache.erase(program);
				return false;
			}
			if (!inserted) {
				// A later record's plan carries what the program learned since its first:
				// lowered runtime layout threshold and grown table slots.
				ShaderRecompiler::IR::ResourcePlan later;
				if (!ShaderRecompiler::IR::LoadResourcePlan(plan, later)) return false;
				ShaderRecompiler::IR::MergeRuntimeLayoutState(program->second.resource_plan, later);
			}
			module.module = CompileSPV(spirv, m_graphics.device);
			SeedBufferLayoutClasses(program->second.specialization, module.specialization);
			program->second.modules.push_back(std::move(module));
			break;
		}
		case Record::GraphicsPipeline: {
			GraphicsPipelineKey key;
			reader.Raw(&key, sizeof(key));
			if (!complete()) {
				return false;
			}
			// WarmUp creates the pipeline once every record is loaded.
			m_graphics_pipelines.try_emplace(key);
			break;
		}
		case Record::TessellationLayout: {
			uint64_t                    key = 0;
			ShaderTessellationInputInfo layout;
			IoAll(reader, key, layout);
			if (!complete()) {
				return false;
			}
			m_tess_layouts.try_emplace(key, layout);
			break;
		}
		case Record::Complete: {
			if (!complete()) {
				return false;
			}
			m_store_complete = true;
			break;
		}
		default: return false;
	}
	records = rest;
	return true;
}

// Records are encoded here, since programs and modules change later.
void PipelineCache::StoreModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, ShaderRecompiler::IR::SaveResourcePlan(program.resource_plan));
	IoModule(record, module);
	IoAll(record, spirv);
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StorePipeline(const GraphicsPipelineKey& key, bool recipe) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::GraphicsPipeline);
	record.Raw(&key, sizeof(key));
	if (recipe && m_recipes) {
		m_recipes.Append(std::vector<uint8_t>(record.bytes));
	}
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout,
                                bool recipe) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::TessellationLayout, key, layout);
	if (recipe && m_recipes) {
		m_recipes.Append(std::vector<uint8_t>(record.bytes));
	}
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StoreRecipe(const ProgramKey& key, const Program& program,
                                const ShaderModule& module,
                                const ShaderRecompiler::CompileOptions& options,
                                std::span<const uint32_t> code,
                                ShaderRecompiler::IR::PushData::Window push_data) {
	if (!m_recipes) {
		return;
	}
	std::vector<uint8_t> input;
	switch (key.stage) {
		case ShaderType::Pixel: input = InputInfoBytes(*options.input_info.pixel); break;
		case ShaderType::Compute: input = InputInfoBytes(*options.input_info.compute); break;
		default: input = InputInfoBytes(*options.input_info.vertex); break;
	}
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, module.id, input, options.wave_size, options.user_data_base,
	      static_cast<uint32_t>(options.user_data.size()),
	      std::vector<uint32_t>(code.begin(), code.end()),
	      std::vector<uint32_t>(options.back_code.begin(), options.back_code.end()),
	      push_data.begin, push_data.end, program.specialization,
	      program.resource_plan.runtime_layout_min_candidates,
	      program.resource_plan.runtime_layout_slots);
	m_recipes.Append(std::move(record.bytes));
}

std::vector<std::vector<uint8_t>> PipelineCache::OpenRecipes(const std::filesystem::path& store,
                                                             bool                         load) {
	const auto path   = std::filesystem::path(store).replace_extension(".recipes");
	const auto header = RecipeHeader();
	const auto bytes  = ReadWholeFile(path);
	std::vector<std::vector<uint8_t>> records;
	uint64_t                          kept = 0;
	if (bytes.size() >= header.size() &&
	    std::ranges::equal(std::span(bytes).first(header.size()), header)) {
		auto                 rest = std::span<const uint8_t>(bytes).subspan(header.size());
		std::vector<uint8_t> raw;
		while (NextFrame(rest, load ? &raw : nullptr)) {
			if (load) records.push_back(std::move(raw));
		}
		// A damaged record ends the recipes; the records before it stay.
		kept = bytes.size() - rest.size();
	}
	m_recipes.Open(path, header, kept);
	return records;
}

std::vector<PipelineCache::Recipe>
PipelineCache::ParseRecipes(std::span<const std::vector<uint8_t>> records, uint64_t trace_hash,
                            size_t& skipped, std::vector<GraphicsPipelineKey>* graphics_keys) {
	std::vector<Recipe>          recipes;
	std::unordered_set<uint64_t> ids;
	for (const auto& raw: records) {
		Reader     reader {raw};
		auto       type     = Record::Module;
		const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
		IoAll(reader, type);
		switch (type) {
			case Record::Module: {
				Recipe recipe;
				IoKey(reader, recipe.key);
				IoAll(reader, recipe.id, recipe.input, recipe.wave_size, recipe.user_data_base,
				      recipe.user_data_count, recipe.code, recipe.back_code, recipe.push_data.begin,
				      recipe.push_data.end, recipe.specialization, recipe.min_candidates,
				      recipe.slots);
				if (!complete()) {
					skipped++;
				} else if (trace_hash != 0u && recipe.key.hash != trace_hash) {
					// A targeted trace only rebuilds the requested shader's module recipes.
				} else if (ids.insert(recipe.id).second) {
					recipes.push_back(std::move(recipe));
				}
				break;
			}
			case Record::GraphicsPipeline: {
				if (trace_hash != 0u) break;
				GraphicsPipelineKey key;
				reader.Raw(&key, sizeof(key));
				if (!complete()) break;
				if (graphics_keys != nullptr) {
					graphics_keys->push_back(key);
				} else if (m_graphics_pipelines.try_emplace(key).second) {
					// WarmUp creates the pipeline once the modules are built.
					StorePipeline(key, false);
				}
				break;
			}
			case Record::TessellationLayout: {
				if (trace_hash != 0u) break;
				uint64_t                    key = 0;
				ShaderTessellationInputInfo layout;
				IoAll(reader, key, layout);
				if (complete() && m_tess_layouts.try_emplace(key, layout).second) {
					StoreLayout(key, layout, false);
				}
				break;
			}
			default: skipped++; break;
		}
	}
	if (graphics_keys != nullptr) {
		// Recipes are only appended, so a key can repeat across runs: keep its first record.
		std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash> seen;
		seen.reserve(graphics_keys->size());
		std::erase_if(*graphics_keys, [&](const GraphicsPipelineKey& key) {
			return !seen.insert(key).second;
		});
	}
	return recipes;
}

std::optional<PipelineCache::RecipeBuilt>
PipelineCache::BuildRecipe(const GraphicContext& graphics, const Recipe& recipe, uint64_t trace_hash) {
	try {
		ShaderVertexInputInfo            vertex {};
		ShaderPixelInputInfo             pixel {};
		ShaderComputeInputInfo           compute {};
		ShaderRecompiler::CompileOptions options;
		bool                             input = false;
		switch (recipe.key.stage) {
			case ShaderType::Pixel:
				input                    = InputInfoFromBytes(recipe.input, pixel);
				options.input_info.pixel = &pixel;
				break;
			case ShaderType::Compute:
				input                      = InputInfoFromBytes(recipe.input, compute);
				options.input_info.compute = &compute;
				break;
			default:
				input                     = InputInfoFromBytes(recipe.input, vertex);
				options.input_info.vertex = &vertex;
				break;
		}
		if (!input) return std::nullopt;
		const std::vector<uint32_t> user_data(recipe.user_data_count);
		options.stage           = recipe.key.stage;
		options.wave_size       = recipe.wave_size;
		options.user_data_base  = recipe.user_data_base;
		options.shader_hash     = recipe.key.hash;
		options.dump_ir         = trace_hash != 0u && recipe.key.hash == trace_hash;
		options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
		options.user_data       = user_data;
		options.back_code       = recipe.back_code;
		// Only programs without GPU-selected calls have recipes.
		const auto source = ShaderRecompiler::PrepareShaderSource(recipe.code, options);
		if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) return std::nullopt;
		auto        translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
		const auto& info       = translated.program.info;
		const auto& resources  = recipe.specialization;
		if (resources.buffers.size() < info.buffers.size() ||
		    resources.images.size() < info.images.size() ||
		    resources.samplers.size() < info.samplers.size()) {
			return std::nullopt;
		}
		auto plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		plan.runtime_layout_min_candidates = recipe.min_candidates;
		plan.runtime_layout_slots          = recipe.slots;
		auto module = BuildModule(graphics, recipe.key, options, std::move(translated),
		                          recipe.specialization, {}, recipe.push_data);
		return RecipeBuilt {.plan = std::move(plan), .module = std::move(module)};
	} catch (...) {
		// Resource tracking that fails (UnsupportedComputeShader) or anything else the
		// recompiler throws leaves the program to compile at run time.
		return std::nullopt;
	}
}

bool PipelineCache::AdoptRecipeModule(const ProgramKey& key, RecipeBuilt built) {
	auto& [plan, module]           = built;
	const auto [program, inserted] = m_program_cache.try_emplace(key);
	if (inserted) {
		program->second.resource_plan = std::move(plan);
	} else {
		// The run may have compiled this very module itself meanwhile.
		if (std::ranges::any_of(program->second.modules,
		                        [&](const ShaderModule& m) { return m.id == module.module.id; })) {
			return false;
		}
		ShaderRecompiler::IR::MergeRuntimeLayoutState(program->second.resource_plan, plan);
	}
	StoreModule(program->first, program->second, module.module, module.spirv);
	// As for a module loaded from the store (LoadRecord).
	SeedBufferLayoutClasses(program->second.specialization, module.module.specialization);
	program->second.modules.push_back(std::move(module.module));
	return true;
}

void PipelineCache::RebuildFromRecipes(std::span<const std::vector<uint8_t>> records) {
	const auto start = std::chrono::steady_clock::now();
	const char* trace_hash_text = std::getenv("KYTY_PIPELINE_TRACE_HASH");
	const auto  trace_hash =
	    trace_hash_text != nullptr ? std::strtoull(trace_hash_text, nullptr, 0) : 0u;
	size_t skipped_parse = 0;
	auto   recipes       = ParseRecipes(records, trace_hash, skipped_parse, nullptr);
	// What an unfinished store already has is not built again.
	const auto loaded = MapModules();
	std::erase_if(recipes, [&](const Recipe& recipe) { return loaded.contains(recipe.id); });

	std::vector<std::optional<RecipeBuilt>> built(recipes.size());
	Common::ParallelFor(recipes.size(), WarmUpThreads(), [&](size_t i) {
		built[i] = BuildRecipe(m_graphics, recipes[i], trace_hash);
	});

	size_t rebuilt = 0;
	for (size_t i = 0; i < recipes.size(); i++) {
		if (!built[i]) continue;
		const auto handle = built[i]->module.module.module;
		if (!AdoptRecipeModule(recipes[i].key, std::move(*built[i]))) {
			m_graphics.device.destroyShaderModule(handle, nullptr);
			continue;
		}
		rebuilt++;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: rebuilt {} modules from recipes ({} skipped) in {} ms\n", rebuilt,
	    skipped_parse + (recipes.size() - rebuilt),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
	if (trace_hash == 0u) StoreComplete();
}

void PipelineCache::StoreComplete() {
	if (!m_store) return;
	Writer record;
	IoAll(record, Record::Complete);
	m_store.Append(std::move(record.bytes));
	m_store_complete = true;
}

void PipelineCache::StartRecipeWarmup(std::vector<Recipe> recipes,
                                      std::vector<GraphicsPipelineKey> graphics,
                                      const ModuleMap& loaded, size_t skipped) {
	using GraphicsState = RecipeWarmup::GraphicsState;
	auto warmup     = std::make_shared<RecipeWarmup>();
	warmup->skipped = skipped;
	// Compute first, in first-use order: the render thread has to wait for a compute pipeline,
	// while a draw whose graphics pipeline is missing is skipped until an async build ends.
	const auto compute_end = std::stable_partition(recipes.begin(), recipes.end(), [](const Recipe& r) {
		return r.key.stage == ShaderType::Compute;
	});
	warmup->compute_items = static_cast<size_t>(compute_end - recipes.begin());
	warmup->items.reserve(recipes.size());
	auto& by_id = warmup->by_id;
	by_id.reserve(recipes.size());
	for (auto& recipe: recipes) {
		const auto index = static_cast<uint32_t>(warmup->items.size());
		warmup->by_key[recipe.key].items.push_back(index);
		by_id.emplace(recipe.id, index);
		warmup->items.push_back({.recipe = std::move(recipe)});
	}
	// Each stage is a module of this rebuild or one the store already had; a pipeline with a
	// stage in neither is left to the run.
	warmup->graphics.reserve(graphics.size());
	for (const auto& key: graphics) {
		RecipeWarmup::Graphics entry {.key = key};
		bool                   complete = true;
		for (size_t s = 0; s < entry.items.size() && complete; s++) {
			const auto id = key.stage_ids[s];
			if (id == 0) continue;
			if (const auto found = by_id.find(id); found != by_id.end()) {
				entry.items[s] = static_cast<int32_t>(found->second);
				entry.missing++;
			} else if (const auto module = loaded.find(id);
			           module != loaded.end() && module->second != nullptr) {
				warmup->loaded.try_emplace(id, *module->second);
			} else {
				complete = false;
			}
		}
		if (!complete) continue;
		const auto index = static_cast<uint32_t>(warmup->graphics.size());
		for (const auto item: entry.items) {
			if (item >= 0) warmup->items[item].dependents.push_back(index);
		}
		if (entry.missing == 0) {
			entry.state = GraphicsState::Ready;
			warmup->ready_graphics.push_back(index);
		}
		warmup->graphics_index.emplace(key, index);
		warmup->graphics.push_back(entry);
	}
	if (warmup->items.empty() && warmup->graphics.empty()) {
		StoreComplete();
		return;
	}
	// Half the host: the render thread's own compiles and the driver's must not wait for these,
	// which also run at a lower priority. KYTY_WARMUP_THREADS overrides.
	const size_t threads = std::getenv("KYTY_WARMUP_THREADS") != nullptr
	                           ? WarmUpThreads()
	                           : std::max<size_t>(WarmUpThreads() / 2u, 1u);
	warmup->workers_left = threads;
	const auto build     = FirstBuild();
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: rebuilding {} modules ({} compute) and {} graphics pipelines from recipes in the "
	    "background with {} threads\n",
	    warmup->items.size(), warmup->compute_items, warmup->graphics.size(), threads));

	// Raw pointers: the cache joins the workers before it releases these.
	auto* state        = warmup.get();
	auto* graphics_ctx = &m_graphics;
	const auto driver_caches = m_driver_caches;
	for (size_t t = 0; t < threads; t++) {
		warmup->workers.emplace_back([=] {
			using State = RecipeWarmup::State;
			Common::Thread::LowerCurrentThreadPriority();
			for (;;) {
				bool     module_job = false;
				uint32_t index      = 0;
				{
					std::unique_lock lock(state->mutex);
					bool             found = false;
					while (!found) {
						if (state->stop) break;
						while (!found && !state->urgent.empty()) {
							const auto u = state->urgent.front();
							state->urgent.pop_front();
							if (state->items[u].state != State::Queued) continue;
							index                 = u;
							state->items[u].state = State::Building;
							state->in_flight++;
							module_job = true;
							found      = true;
						}
						if (found) break;
						while (state->next < state->items.size() &&
						       state->items[state->next].state != State::Queued) {
							state->next++;
						}
						// Then a ready pipeline: its modules were needed at about this point.
						if (state->next >= state->compute_items && !state->ready_graphics.empty()) {
							index = state->ready_graphics.front();
							state->ready_graphics.pop_front();
							auto& g = state->graphics[index];
							if (g.state != GraphicsState::Ready) continue; // Taken meanwhile.
							g.state = GraphicsState::Building;
							found   = true;
							break;
						}
						if (state->next < state->items.size()) {
							index = static_cast<uint32_t>(state->next++);
							state->items[index].state = State::Building;
							state->in_flight++;
							module_job = true;
							found      = true;
							break;
						}
						// Modules the render thread builds can still release pipelines.
						if (state->in_flight == 0) break;
						state->changed.wait(lock);
					}
					if (!found) break;
				}
				if (module_job) {
					auto     result = BuildRecipe(*graphics_ctx, state->items[index].recipe, 0);
					Pipeline compute;
					if (result && result->module.module.info.stage == ShaderType::Compute) {
						CreatePipelineInternal(*graphics_ctx, compute, result->module.module,
						                       driver_caches, build);
					}
					state->Finish(index, std::move(result), compute);
					continue;
				}
				Pipeline pipeline;
				CreatePipelineInternal(*graphics_ctx, pipeline, state->graphics[index].key,
				                       state->Stages(index), driver_caches, build);
				std::lock_guard lock(state->mutex);
				state->graphics[index].state = GraphicsState::Done;
				state->finished_graphics.push_back({state->graphics[index].key, pipeline});
				state->graphics_built += pipeline.pipeline != nullptr ? 1u : 0u;
				state->pending.fetch_add(1, std::memory_order_release);
			}
			{
				std::lock_guard lock(state->mutex);
				if (--state->workers_left == 0) {
					state->pending.fetch_add(1, std::memory_order_release);
					Log::WriteToConsoleAndLog(fmt::format(
					    "Shader cache: background rebuild finished: {} modules ({} skipped), {} "
					    "graphics pipelines in {} ms\n",
					    state->built, state->skipped, state->graphics_built,
					    std::chrono::duration_cast<std::chrono::milliseconds>(
					        std::chrono::steady_clock::now() - state->start)
					        .count()));
				}
			}
			state->changed.notify_all();
		});
	}
	m_recipe_warmup = std::move(warmup);
}

void PipelineCache::AdoptRecipeCompute(uint64_t id, Pipeline pipeline, const ShaderModule& module) {
	auto [it, inserted] = m_compute_pipelines.try_emplace(id, pipeline);
	if (!inserted && it->second.pipeline == nullptr && !m_speculative_compute_builds.contains(id)) {
		// A layout without a pipeline that nothing will fill: take ours instead.
		DestroyLayouts(it->second);
		it->second = pipeline;
		inserted   = true;
	}
	if (!inserted) {
		m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
		DestroyLayouts(pipeline);
		return;
	}
	if (it->second.unoptimized) {
		QueueOptimized(it->second, [this, copy = std::make_shared<ShaderModule>(module)](
		                               Pipeline& layouts) {
			CreatePipelineInternal(m_graphics, layouts, *copy, m_driver_caches,
			                       PipelineBuild::Optimize);
		});
	}
}

void PipelineCache::DestroyLayouts(const Pipeline& pipeline) {
	if (pipeline.pipeline_layout) m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	if (pipeline.descriptor_set_layout) {
		m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	}
}

void PipelineCache::AdoptRecipeWarmup(const ProgramKey* only) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr || warmup->pending.load(std::memory_order_acquire) == 0) return;
	using State = RecipeWarmup::State;
	std::vector<uint32_t>                       taken;
	std::vector<RecipeWarmup::GraphicsBuilt>    graphics;
	std::vector<std::pair<uint32_t, Pipeline>> computes;
	bool                                        complete = false;
	{
		std::lock_guard lock(warmup->mutex);
		std::erase_if(warmup->finished, [&](uint32_t i) {
			auto& item = warmup->items[i];
			if (only != nullptr && !(item.recipe.key == *only)) return false;
			item.state = State::Adopted;
			taken.push_back(i);
			if (item.compute.pipeline != nullptr) {
				computes.emplace_back(i, item.compute);
				item.compute = {};
			}
			return true;
		});
		// A pipeline is no module pointer: it can be taken at any lookup.
		graphics.swap(warmup->finished_graphics);
		warmup->adopted += taken.size();
		complete = warmup->workers_left == 0 && warmup->finished.empty() &&
		           warmup->adopted == warmup->items.size();
		warmup->pending.store(warmup->finished.size(), std::memory_order_relaxed);
	}
	for (const auto i: taken) {
		auto& item = warmup->items[i];
		if (!item.built) continue;
		const auto handle = item.built->module.module.module;
		if (!AdoptRecipeModule(item.recipe.key, std::move(*item.built))) {
			// The run built this module itself. Copies of it may sit in queued builds.
			m_recipe_orphans.push_back(handle);
		}
		item.built.reset();
	}
	bool created = !computes.empty();
	for (auto& [i, pipeline]: computes) {
		const auto& module = *warmup->items[i].module;
		AdoptRecipeCompute(module.id, pipeline, module);
	}
	for (auto& [key, pipeline]: graphics) {
		auto it = m_graphics_pipelines.find(key);
		if (pipeline.pipeline == nullptr) {
			// Failed: an empty slot left for this build is freed, so the next draw builds it.
			DestroyLayouts(pipeline);
			if (it != m_graphics_pipelines.end() && it->second.pipeline == nullptr &&
			    !m_async_graphics_builds.contains(key)) {
				DestroyLayouts(it->second);
				m_graphics_pipelines.erase(it);
			}
			continue;
		}
		if (it == m_graphics_pipelines.end()) {
			it = m_graphics_pipelines.emplace(key, pipeline).first;
		} else if (it->second.pipeline == nullptr && !m_async_graphics_builds.contains(key)) {
			DestroyLayouts(it->second);
			it->second = pipeline;
		} else {
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			DestroyLayouts(pipeline);
			continue;
		}
		StorePipeline(key, false);
		if (it->second.unoptimized) {
			auto copies = std::make_shared<std::array<std::optional<ShaderModule>, 4>>();
			const auto stages = warmup->Stages(warmup->graphics_index.at(key));
			for (size_t s = 0; s < stages.size(); s++) {
				if (stages[s] != nullptr) (*copies)[s] = *stages[s];
			}
			QueueOptimized(it->second, [this, key, copies](Pipeline& layouts) {
				std::array<const ShaderModule*, 4> stages {};
				for (size_t s = 0; s < stages.size(); s++) {
					if ((*copies)[s]) stages[s] = &*(*copies)[s];
				}
				CreatePipelineInternal(m_graphics, layouts, key, stages, m_driver_caches, PipelineBuild::Optimize);
			});
		}
		created = true;
	}
	if (created) CheckpointDriverCache();
	if (complete) {
		// Every recipe is in the store now: the next run loads it and rebuilds nothing.
		StopRecipeWarmup();
		StoreComplete();
		Log::WriteToConsoleAndLog("Shader cache: store complete\n");
	}
}

bool PipelineCache::QueueRecipes(const ProgramKey& key) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return true;
	const auto found = warmup->by_key.find(key);
	if (found == warmup->by_key.end() || found->second.taken) return true;
	using State = RecipeWarmup::State;
	bool ready  = true;
	bool queued = false;
	{
		std::lock_guard lock(warmup->mutex);
		for (const auto i: found->second.items) {
			auto& item = warmup->items[i];
			if (item.state >= State::Done) continue;
			ready = false;
			if (item.state == State::Queued && !item.urgent) {
				item.urgent = true;
				warmup->urgent.push_back(i);
				queued = true;
			}
		}
	}
	if (queued) warmup->changed.notify_all();
	return ready;
}

bool PipelineCache::AwaitRecipes(const ProgramKey& key) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return true;
	const auto found = warmup->by_key.find(key);
	if (found == warmup->by_key.end() || found->second.taken) return true;
	using State      = RecipeWarmup::State;
	const auto& list = found->second.items;
	// A lookahead never waits: its recipes are built ahead of the others, modules and compute
	// pipelines, so that the dispatch it saw finds them. Unless KYTY_ASYNC_GRAPHICS=0, a draw is
	// skipped until the workers have built them; draws are skipped for their pipelines anyway. A
	// dispatch waits: what it writes decides whether it may be skipped, and only its module tells.
	if (m_speculative || (m_async_graphics && key.stage != ShaderType::Compute)) {
		if (!QueueRecipes(key)) return false;
		found->second.taken = true; // First: adopting may end the rebuild.
		AdoptRecipeWarmup(&key);
		return true;
	}
	std::vector<uint32_t> claimed;
	{
		std::lock_guard lock(warmup->mutex);
		for (const auto i: list) {
			if (warmup->items[i].state != State::Queued) continue;
			warmup->items[i].state = State::Building;
			warmup->in_flight++;
			claimed.push_back(i);
		}
	}
	// Not started yet: build them here, all variants at once.
	if (!claimed.empty()) {
		// Without async compute, a compute variant's pipeline too: otherwise each would be built
		// alone at its dispatch.
		std::vector<std::optional<RecipeBuilt>> results(claimed.size());
		std::vector<Pipeline>                   computes(claimed.size());
		const auto                              build = FirstBuild();
		Common::ParallelFor(claimed.size(), std::min(claimed.size(), WarmUpThreads()), [&](size_t k) {
			results[k] = BuildRecipe(m_graphics, warmup->items[claimed[k]].recipe, 0);
			if (!m_async_compute && results[k] &&
			    results[k]->module.module.info.stage == ShaderType::Compute) {
				CreatePipelineInternal(m_graphics, computes[k], results[k]->module.module,
				                       m_driver_caches, build);
			}
		});
		for (size_t k = 0; k < claimed.size(); k++) {
			warmup->Finish(claimed[k], std::move(results[k]), computes[k]);
		}
	}
	{
		std::unique_lock lock(warmup->mutex);
		warmup->changed.wait(lock, [&] {
			return std::ranges::none_of(
			    list, [&](uint32_t i) { return warmup->items[i].state == State::Building; });
		});
	}
	// Only this key's modules: other programs may have module pointers in use.
	found->second.taken = true; // First: adopting may end the rebuild.
	AdoptRecipeWarmup(&key);
	return true;
}

bool PipelineCache::WaitForRecipeWorkers(std::chrono::milliseconds timeout) const {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return true;
	std::unique_lock lock(warmup->mutex);
	return warmup->changed.wait_for(lock, timeout, [&] { return warmup->workers_left == 0; });
}

const char* PipelineCache::RecipeState(uint64_t module_id) const {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return "no rebuild";
	const auto found = warmup->by_id.find(module_id);
	if (found == warmup->by_id.end()) return "no recipe";
	std::lock_guard lock(warmup->mutex);
	switch (warmup->items[found->second].state) {
		case RecipeWarmup::State::Queued: return "recipe queued";
		case RecipeWarmup::State::Building: return "recipe building";
		case RecipeWarmup::State::Done: return "recipe done";
		default: return "recipe adopted";
	}
}

bool PipelineCache::ClaimRecipeGraphics(const GraphicsPipelineKey& key) {
	auto* warmup = m_recipe_warmup.get();
	if (warmup == nullptr) return false;
	const auto found = warmup->graphics_index.find(key);
	if (found == warmup->graphics_index.end()) return false;
	using GraphicsState = RecipeWarmup::GraphicsState;
	std::lock_guard lock(warmup->mutex);
	auto&           state = warmup->graphics[found->second].state;
	switch (state) {
		case GraphicsState::Waiting:
		case GraphicsState::Ready: state = GraphicsState::Taken; return false;
		// Its draws are skipped until the next lookup takes the finished pipeline.
		case GraphicsState::Building:
		case GraphicsState::Done: return true;
		default: return false;
	}
}

void PipelineCache::StopRecipeWarmup() {
	auto warmup = std::move(m_recipe_warmup);
	if (warmup == nullptr) return;
	{
		std::lock_guard lock(warmup->mutex);
		warmup->stop = true;
	}
	warmup->changed.notify_all();
	for (auto& worker: warmup->workers) worker.join();
	// What was never adopted. A queued optimized build of an adopted graphics pipeline may still
	// use such a module, so modules go with the orphans, destroyed after the optimizer stops.
	for (auto& item: warmup->items) {
		if (item.built) m_recipe_orphans.push_back(item.built->module.module.module);
		if (item.compute.pipeline != nullptr) {
			m_graphics.device.destroyPipeline(item.compute.pipeline, nullptr);
			DestroyLayouts(item.compute);
		}
	}
	for (auto& built: warmup->finished_graphics) {
		if (built.pipeline.pipeline != nullptr) m_graphics.device.destroyPipeline(built.pipeline.pipeline, nullptr);
		DestroyLayouts(built.pipeline);
	}
}

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
		}
	}
	return modules;
}

bool PipelineCache::CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                           const ModuleMap& modules, PipelineBuild build) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return false;
		}
		stages[i] = found->second;
	}
	CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_caches,
	                       build);
	return true;
}

} // namespace Libs::Graphics
