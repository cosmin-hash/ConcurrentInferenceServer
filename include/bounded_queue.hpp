#pragma once
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>   // std::move

// A fixed-capacity, thread-safe queue with an explicit backpressure policy.
// Structurally the same pattern as the bounded FrameQueue in QtOpenGLQuadPlayers:
// producers are throttled when the queue is full, consumers block when empty,
// and close() unblocks everyone for a deterministic shutdown.
//
// Two producer policies are offered:
//   push()     - blocks until a slot frees up (or the queue closes)
//   try_push() - returns false immediately if full (reject-when-full backpressure)
template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity) : capacity_(capacity) {}

    // Blocking push. Returns false if the queue was closed.
    bool push(T item) {
        std::unique_lock<std::mutex> lock(mtx_);
        not_full_.wait(lock, [&] { return closed_ || queue_.size() < capacity_; });
        if (closed_) return false;
        queue_.push_back(std::move(item));
        lock.unlock();
        not_empty_.notify_one();
        return true;
    }

    // Non-blocking push. Returns false if full or closed (backpressure signal).
    bool try_push(T item) {
        std::unique_lock<std::mutex> lock(mtx_);
        if (closed_ || queue_.size() >= capacity_) return false;
        queue_.push_back(std::move(item));
        lock.unlock();
        not_empty_.notify_one();
        return true;
    }

    // Blocking pop. Returns nullopt only when the queue is closed AND drained.
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mtx_);
        not_empty_.wait(lock, [&] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) return std::nullopt;   // closed and drained
        T item = std::move(queue_.front());
        queue_.pop_front();
        lock.unlock();
        not_full_.notify_one();
        return item;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            closed_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return queue_.size();
    }

private:
    mutable std::mutex mtx_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::deque<T> queue_;
    std::size_t capacity_;
    bool closed_ = false;
};
