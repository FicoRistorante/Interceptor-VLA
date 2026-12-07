#include <arpa/inet.h>
#include <csignal>
#include <cstdint>
#include <gz/msgs/image.pb.h>
#include <gz/transport/Node.hh>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

std::mutex client_mtx;
int client_fd = -1;

// Sends exactly `len` bytes over TCP, handling partial writes.
bool send_all(int fd, const void* data, size_t len) {
    const char* ptr = static_cast<const char*>(data);
    while (len > 0) {
        ssize_t sent = send(fd, ptr, len, 0);
        if (sent <= 0) return false;
        ptr += sent;
        len -= sent;
    }
    return true;
}

// Callback invoked for each Gazebo camera frame; streams 12-byte header + raw RGB over TCP.
void on_image(const gz::msgs::Image& msg) {
    std::lock_guard<std::mutex> lock(client_mtx);
    if (client_fd < 0) return;

    uint32_t header[3] = {
        static_cast<uint32_t>(msg.width()),
        static_cast<uint32_t>(msg.height()),
        static_cast<uint32_t>(msg.data().size())
    };

    if (!send_all(client_fd, header, sizeof(header)) ||
        !send_all(client_fd, msg.data().data(), msg.data().size())) {
        std::cout << "[CAM-BRIDGE] Client disconnected." << std::endl;
        close(client_fd);
        client_fd = -1;
    }
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    std::string topic = (argc > 1) ? argv[1] : "/camera";

    gz::transport::Node node;
    if (!node.Subscribe(topic, on_image)) {
        std::cerr << "[CAM-BRIDGE] Failed to subscribe to topic: " << topic << std::endl;
        return 1;
    }
    std::cout << "[CAM-BRIDGE] Subscribed to " << topic << " -> streaming on TCP 5558" << std::endl;

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        std::cerr << "[CAM-BRIDGE] Failed to create TCP socket." << std::endl;
        return 1;
    }

    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(5558);

    if (bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
        listen(server_fd, 1) < 0) {
        std::cerr << "[CAM-BRIDGE] Failed to bind/listen on TCP 5558." << std::endl;
        close(server_fd);
        return 1;
    }

    while (true) {
        int new_fd = accept(server_fd, nullptr, nullptr);
        if (new_fd >= 0) {
            std::lock_guard<std::mutex> lock(client_mtx);
            if (client_fd >= 0) close(client_fd);
            client_fd = new_fd;
            std::cout << "[CAM-BRIDGE] Python client connected." << std::endl;
        }
    }
    return 0;
}
