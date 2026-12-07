#pragma once

#include "sa3_platform.h"

#include <charconv>   // std::to_chars
#include <cstddef>    // std::byte, std::size_t
#include <cstdint>    // fixed-width ints
#include <cstdlib>    // std::aligned_alloc, std::free
#include <cassert>    // assert
#include <span>       // std::span
#include <algorithm>  // std::max
#include <new>        // placement new
#include <type_traits>
#include <cstring>    // std::memcpy
#include <string>
#include <string_view>

#if SA3_WINDOWS
#include <malloc.h>   // _aligned_malloc, _aligned_free
#endif

namespace sa3
{
// A chain of fixed-size chunks: when a chunk is full, the next allocation goes in a new one.
// Derived from chowdsp::ChainedArenaAllocator in https://github.com/Chowdhury-DSP/chowdsp_utils.
struct Arena
{
    struct Chunk
    {
        Chunk* next {};
        std::byte* data {};
        size_t bytes_used {};
        size_t size {};
    };

    Chunk* head {};
    Chunk* current {};
    size_t chunk_size {};

    static constexpr size_t default_chunk_size = 1 << 16;
    Arena (size_t alloc_chunk_size = default_chunk_size)
        : chunk_size { alloc_chunk_size }
    {
        head = create_chunk (chunk_size);
        current = head;
    }

    ~Arena()
    {
        for (Chunk* chunk = head; chunk != nullptr;)
        {
            auto* chunk_to_delete = chunk;
            chunk = chunk->next;
#if SA3_WINDOWS
            _aligned_free (chunk_to_delete);
#else
            std::free (chunk_to_delete);
#endif
        }
    }

    void* allocate_bytes (size_t num_bytes, size_t alignment = 8) noexcept
    {
        if (num_bytes > chunk_size)
        {
            assert (false);
            return nullptr; // I think we're handling this correctly, but I want to know when we hit it!
        }

        current->bytes_used = ((current->bytes_used + alignment - 1) / alignment) * alignment;
        if (current->bytes_used + num_bytes > current->size)
        {
            if (current->next == nullptr)
                current->next = create_chunk (std::max (chunk_size, num_bytes + alignment));
            current = current->next;
            return allocate_bytes (num_bytes, alignment);
        }

        auto* ptr = current->data + current->bytes_used;
        current->bytes_used += num_bytes;
        return ptr;
    }

    template <typename T, typename IntType>
    T* allocate (IntType num_Ts, size_t alignment = alignof (T)) noexcept
    {
        return static_cast<T*> (allocate_bytes ((size_t) num_Ts * sizeof (T), alignment));
    }

    template <typename T, typename... Args>
    T* allocate_object (Args&&... args) noexcept
    {
        auto* bytes = allocate_bytes (sizeof (T), alignof (T));
        return new (bytes) T { std::forward<Args> (args)... };
    }

    template <typename T, typename I>
    std::span<T> make_span (I size, size_t alignment = alignof (T))
    {
        return { allocate<T> (size, alignment), static_cast<size_t> (size) };
    }

    // Like make_span(), but the elements are value-initialized (numbers and pointers are zeroed,
    // and default member initializers run), which is what arrays of structs need.
    template <typename T, typename I>
    std::span<T> make_initialized_span (I size, size_t alignment = alignof (T))
    {
        auto span = make_span<T> (size, alignment);
        for (auto& element : span)
            new (&element) T {};
        return span;
    }

    static constexpr size_t chunk_alignment = 64;
    static Chunk* create_chunk (size_t size)
    {
        const auto bytes_needed = size + sizeof (Chunk);
        const auto bytes_needed_padded = ((bytes_needed + chunk_alignment - 1) / chunk_alignment) * chunk_alignment;

#if SA3_WINDOWS
        auto* chunk_data = (std::byte*) _aligned_malloc (bytes_needed_padded, chunk_alignment);
#else
        auto* chunk_data = (std::byte*) std::aligned_alloc (chunk_alignment, bytes_needed_padded);
#endif
        auto* chunk = (Chunk*) chunk_data;
        chunk_data += sizeof (Chunk);

        chunk->next = nullptr;
        chunk->data = chunk_data;
        chunk->bytes_used = 0;
        chunk->size = size;
        return chunk;
    }

    static Arena* bootstrap (size_t alloc_chunk_size = default_chunk_size) noexcept
    {
        // We want one underlying allocation from create_chunk:
        //   [Chunk header][Arena][padding...][user data...]
        //
        // Destructor will still call free() / _aligned_free() on the Chunk*,
        // so we shouldn't disturb that.

        static constexpr size_t data_alignment = 64; // same as chunk_alignment above

        const size_t arena_bytes  = sizeof (Arena);
        const size_t arena_padded_bytes = ((arena_bytes + chunk_alignment - 1) / chunk_alignment) * chunk_alignment;

        const size_t chunk_payload_size = alloc_chunk_size + arena_padded_bytes;
        Chunk* first_chunk = create_chunk (chunk_payload_size);
        if (! first_chunk)
            return nullptr;

        // Arena lives at the beginning of the chunk's data, which is guaranteed to be 64-byte aligned.
        // We deliberately *do not* call the Arena constructor here, because
        // that would allocate its own first chunk and overwrite head/current.
        Arena* arena      = reinterpret_cast<Arena*> (first_chunk->data);
        arena->chunk_size = alloc_chunk_size;
        arena->head       = first_chunk;
        arena->current    = first_chunk;

        // Carve the Arena bytes (plus padding) out of the first chunk's data region.
        first_chunk->data       += arena_padded_bytes;
        first_chunk->size        = alloc_chunk_size;
        first_chunk->bytes_used  = 0;
        first_chunk->next        = nullptr;

        return arena;
    }

    struct Checkpoint
    {
        Chunk* chunk {};
        size_t bytes_used {};
    };

    Checkpoint make_checkpoint() const noexcept
    {
        return {
            .chunk = current,
            .bytes_used = current->bytes_used,
        };
    }

    void restore_checkpoint(const Checkpoint& cp) noexcept
    {
        // Walk from the head until we reach the checkpoint chunk.
        Chunk* chunk = head;
        while (chunk != nullptr && chunk != cp.chunk)
            chunk = chunk->next;

        // If the checkpoint chunk doesn't belong to this arena then bail.
        if (chunk != cp.chunk)
        {
            assert (false && "Checkpoint does not belong to this Arena");
            return;
        }

        // Clear all chunks that come after the checkpoint chunk.
        for (Chunk* to_clear = chunk->next; to_clear != nullptr; to_clear = to_clear->next)
            to_clear->bytes_used = 0;

        chunk->bytes_used = cp.bytes_used;
        current = chunk;
    }
};

/**
 * Frees everything that's allocated from the arena while the scope is alive, once it ends.
 * For scratch memory: allocate what has to stay *before* opening the scope.
 */
struct Arena_Scope
{
    Arena& arena;
    Arena::Checkpoint checkpoint;

    explicit Arena_Scope (Arena& a) noexcept : arena { a }, checkpoint { a.make_checkpoint() } {}
    ~Arena_Scope() { arena.restore_checkpoint (checkpoint); }
    Arena_Scope (const Arena_Scope&) = delete;
    Arena_Scope& operator= (const Arena_Scope&) = delete;
};

namespace format_detail
{
    // Integers are rendered into a small buffer that lives as long as the arena_format() call
    struct Integer_Text
    {
        char buffer[24] {};
        std::string_view text {};

        template <typename T>
        explicit Integer_Text (T value)
        {
            text = { buffer, static_cast<size_t> (std::to_chars (buffer, buffer + sizeof (buffer), value).ptr - buffer) };
        }
    };

    inline std::string_view to_sv (const Integer_Text& v) { return v.text; }

    template <typename T>
    constexpr bool is_integer_arg = std::is_integral_v<std::remove_cvref_t<T>> && ! std::is_same_v<std::remove_cvref_t<T>, bool>;

    template <typename T>
    decltype (auto) as_text (T&& arg)
    {
        if constexpr (is_integer_arg<T>)
            return Integer_Text { arg };
        else
            return std::forward<T> (arg);
    }

    inline std::string_view to_sv (std::string_view v) { return v; }
    inline std::string_view to_sv (const std::string& v) { return v; }
    inline std::string_view to_sv (const char* v) { return v ? std::string_view { v } : std::string_view {}; }
    inline std::string_view to_sv (char* v) { return v ? std::string_view { v } : std::string_view {}; }
    inline size_t formatted_size (std::string_view fmt) { return fmt.size(); }

    template <typename Arg, typename... Rest>
    size_t formatted_size (std::string_view fmt, Arg&& arg, Rest&&... rest)
    {
        const auto pos = fmt.find ("{}");
        const auto sv = to_sv (std::forward<Arg> (arg));
        return pos
               + sv.size()
               + formatted_size (fmt.substr (pos + 2), std::forward<Rest> (rest)...);
    }

    inline char* write_fmt (char* out, std::string_view fmt)
    {
        std::memcpy (out, fmt.data(), fmt.size());
        return out + fmt.size();
    }

    template <typename Arg, typename... Rest>
    char* write_fmt (char* out, std::string_view fmt, Arg&& arg, Rest&&... rest)
    {
        const auto pos = fmt.find ("{}");

        std::memcpy (out, fmt.data(), pos);
        out += pos;

        const auto sv = to_sv (std::forward<Arg> (arg));
        std::memcpy (out, sv.data(), sv.size());
        out += sv.size();

        return write_fmt (out, fmt.substr (pos + 2), std::forward<Rest> (rest)...);
    }
} // namespace format_detail

namespace format_detail
{
    template <typename... Args>
    std::string_view format_impl (Arena& allocator, std::string_view fmt, Args&&... args)
    {
        const auto size = formatted_size (fmt, args...);
        auto* buffer = static_cast<char*> (allocator.allocate_bytes (size + 1));
        char* end = write_fmt (buffer, fmt, std::forward<Args> (args)...);
        *end = '\0';
        return { buffer, size };
    }
} // namespace format_detail

/**
 * Substitutes each "{}" in `fmt` with the next argument: strings (anything that converts to a
 * string_view) and integers. The result is allocated from the arena, and it's null-terminated,
 * so its .data() is a C string. There has to be exactly one argument per "{}".
 */
template <typename... Args>
std::string_view arena_format (Arena& allocator, std::string_view fmt, Args&&... args)
{
    return format_detail::format_impl (allocator, fmt, format_detail::as_text (std::forward<Args> (args))...);
}

template <typename T>
std::span<T> concat_spans (Arena& arena, std::initializer_list<std::span<const T>> spans)
{
    size_t size = 0;
    for (auto s : spans)
        size += s.size();

    const auto span = arena.make_span<T> (size);
    size_t count = 0;
    for (auto s : spans)
    {
        std::copy (s.begin(), s.end(), span.begin() + (int) count);
        count += s.size();
    }

    return span;
}
}
