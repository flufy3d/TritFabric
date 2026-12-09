// TritFabric server — minimal dependency-free HTTP/1.1 server on Winsock (no TLS: bind to loopback or put a
// reverse proxy in front for anything else).
//
// One thread per connection, keep-alive, Content-Length request bodies, `Expect: 100-continue`. A handler
// answers with send() (Content-Length body) or begin_stream() / write() / end_stream() (chunked transfer
// encoding, used for Server-Sent Events). write() returns false once the client is gone and client_gone()
// probes the socket without writing, so a long generation can stop when nobody listens any more.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

namespace tritfabric::srv {

struct HttpRequest {
    std::string method;  // upper case
    std::string path;    // without the query string
    std::string query;
    std::map<std::string, std::string> headers;  // lower-case names
    std::string body;
    std::string remote;  // peer address
    bool loopback = false;
    const std::string* header(const std::string& lower_name) const {
        const auto it = headers.find(lower_name);
        return it == headers.end() ? nullptr : &it->second;
    }
};

class HttpResponse {
public:
    explicit HttpResponse(uintptr_t sock) : sock_(sock) {}
    // Complete response with a Content-Length body.
    void send(int status, std::string_view content_type, std::string_view body);
    // Chunked response (200). After begin_stream() only write() / end_stream() may follow.
    bool begin_stream(std::string_view content_type);
    bool write(std::string_view data);
    void end_stream();
    bool client_gone();
    bool started() const { return started_; }
    bool streaming() const { return streaming_; }
    bool failed() const { return failed_; }
    void add_header(std::string_view name, std::string_view value);

private:
    bool send_all(const char* p, size_t n);
    uintptr_t sock_;
    std::string extra_headers_;
    bool started_ = false, streaming_ = false, failed_ = false, ended_ = false;
};

struct HttpOptions {
    std::string host = "127.0.0.1";
    int port = 8080;
    size_t max_body = size_t{256} << 20;
    int send_timeout_ms = 30000;
};

class HttpServer {
public:
    using Handler = std::function<void(const HttpRequest&, HttpResponse&)>;
    HttpServer(const HttpOptions& o, Handler h);
    ~HttpServer();
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void start();  // binds + listens (throws std::runtime_error with the reason), then accepts on a thread
    void stop();   // closes the listener and every open connection, waits for the connection threads
    int open_connections() const { return n_conn_.load(); }

private:
    void accept_loop();
    void serve(uintptr_t sock, std::string remote, bool loopback);

    HttpOptions o_;
    Handler handler_;
    uintptr_t listener_ = ~uintptr_t{0};
    std::thread accept_thr_;
    std::atomic<bool> stopping_{false};
    std::atomic<int> n_conn_{0};
    std::mutex conn_mu_;
    std::map<uintptr_t, int> conns_;  // open sockets (for stop())
};

const char* http_status_text(int status);

}  // namespace tritfabric::srv
