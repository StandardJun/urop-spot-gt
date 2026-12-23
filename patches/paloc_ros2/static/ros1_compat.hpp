// ROS1 -> ROS2(Humble) 호환 shim — PALoc 이 쓰는 부분집합만 구현 (2026-09-01 포팅)
#pragma once
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/int64_multi_array.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <std_srvs/srv/empty.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2_ros/transform_broadcaster.h>
#include <builtin_interfaces/msg/time.hpp>
#include <boost/bind/bind.hpp>
#include <algorithm>
#include <functional>
#include <memory>
#include <string>

namespace std_msgs {
using Header = std_msgs::msg::Header;
using Float64MultiArray = std_msgs::msg::Float64MultiArray;
using Int64MultiArray = std_msgs::msg::Int64MultiArray;
}
namespace sensor_msgs {
using PointCloud2 = sensor_msgs::msg::PointCloud2;
using Imu = sensor_msgs::msg::Imu;
using NavSatFix = sensor_msgs::msg::NavSatFix;
using PointCloud2ConstPtr = std::shared_ptr<const sensor_msgs::msg::PointCloud2>;
using ImuConstPtr = std::shared_ptr<const sensor_msgs::msg::Imu>;
}
namespace nav_msgs {
using Odometry = nav_msgs::msg::Odometry;
using Path = nav_msgs::msg::Path;
using OdometryConstPtr = std::shared_ptr<const nav_msgs::msg::Odometry>;
}
namespace geometry_msgs {
using PoseStamped = geometry_msgs::msg::PoseStamped;
using PoseWithCovarianceStamped = geometry_msgs::msg::PoseWithCovarianceStamped;
using PoseWithCovarianceStampedConstPtr = std::shared_ptr<const geometry_msgs::msg::PoseWithCovarianceStamped>;
using Quaternion = geometry_msgs::msg::Quaternion;
using Point = geometry_msgs::msg::Point;
using Pose = geometry_msgs::msg::Pose;
}
namespace visualization_msgs {
using Marker = visualization_msgs::msg::Marker;
using MarkerArray = visualization_msgs::msg::MarkerArray;
}
namespace std_srvs {
struct Empty {
    using Request = std_srvs::srv::Empty::Request;
    using Response = std_srvs::srv::Empty::Response;
};
}

namespace paloc_compat {
inline rclcpp::Node::SharedPtr &node() { static rclcpp::Node::SharedPtr n; return n; }
inline double to_sec(const builtin_interfaces::msg::Time &t) { return t.sec + t.nanosec * 1e-9; }
inline double to_sec(const rclcpp::Time &t) { return t.seconds(); }
}

namespace ros {

class Time {
public:
    rclcpp::Time t{0, 0u, RCL_ROS_TIME};
    Time() = default;
    Time(const rclcpp::Time &x) : t(x) {}
    Time(const builtin_interfaces::msg::Time &m) : t(m, RCL_ROS_TIME) {}
    explicit Time(double s) { fromSec(s); }
    static Time now() {
        if (paloc_compat::node()) return Time(paloc_compat::node()->now());
        return Time(rclcpp::Clock(RCL_SYSTEM_TIME).now());
    }
    Time &fromSec(double s) { t = rclcpp::Time(static_cast<int64_t>(s * 1e9), RCL_ROS_TIME); return *this; }
    double toSec() const { return t.seconds(); }
    operator builtin_interfaces::msg::Time() const { return t; }
};

inline bool ok() { return rclcpp::ok(); }
inline void shutdown() { rclcpp::shutdown(); }
inline void spinOnce() {}
using Rate = rclcpp::Rate;

struct TransportHints { TransportHints &tcpNoDelay() { return *this; } };

class Publisher {
public:
    Publisher() = default;
    template <class M>
    static Publisher make(typename rclcpp::Publisher<M>::SharedPtr p) {
        Publisher r; r.impl_ = p;
        r.pub_ = [p](const void *m) { p->publish(*static_cast<const M *>(m)); };
        r.nsub_ = [p]() -> size_t { return p->get_subscription_count(); };
        return r;
    }
    template <class M> void publish(const M &m) const { if (pub_) pub_(&m); }
    size_t getNumSubscribers() const { return nsub_ ? nsub_() : 0; }
private:
    std::shared_ptr<void> impl_;
    std::function<void(const void *)> pub_;
    std::function<size_t()> nsub_;
};

struct Subscriber { std::shared_ptr<void> impl_; };
struct ServiceServer { std::shared_ptr<void> impl_; };

class NodeHandle {
public:
    rclcpp::Node::SharedPtr n = paloc_compat::node();

    template <class M>
    Publisher advertise(const std::string &topic, size_t queue) {
        return Publisher::make<M>(n->create_publisher<M>(topic, rclcpp::QoS(rclcpp::KeepLast(queue))));
    }

    template <class M, class T>
    Subscriber subscribe(const std::string &topic, size_t queue,
                         void (T::*fp)(const std::shared_ptr<const M> &), T *obj,
                         TransportHints = TransportHints()) {
        auto sub = n->create_subscription<M>(topic, rclcpp::QoS(rclcpp::KeepLast(queue)),
            [obj, fp](std::shared_ptr<const M> msg) { (obj->*fp)(msg); });
        Subscriber s; s.impl_ = sub; return s;
    }

    template <class T>
    ServiceServer advertiseService(const std::string &name,
                                   bool (T::*fp)(std_srvs::Empty::Request &, std_srvs::Empty::Response &), T *obj) {
        auto srv = n->create_service<std_srvs::srv::Empty>(name,
            [obj, fp](const std::shared_ptr<std_srvs::srv::Empty::Request> rq,
                      std::shared_ptr<std_srvs::srv::Empty::Response> rs) {
                (obj->*fp)(*rq, *rs);
            });
        ServiceServer s; s.impl_ = srv; return s;
    }

    static std::string key(const std::string &name) {
        std::string k = name; std::replace(k.begin(), k.end(), '/', '.'); return k;
    }
    bool fetch(const std::string &name, rclcpp::Parameter &out) {
        const std::string k = key(name);
        if (!n->has_parameter(k)) return false;
        out = n->get_parameter(k); return true;
    }
    template <class T> void param(const std::string &name, T &v, const T &d) { param_impl(name, v, d); }
    void param_impl(const std::string &name, bool &v, const bool &d) {
        rclcpp::Parameter p; v = d;
        if (fetch(name, p) && p.get_type() == rclcpp::ParameterType::PARAMETER_BOOL) v = p.as_bool();
    }
    void param_impl(const std::string &name, int &v, const int &d) {
        rclcpp::Parameter p; v = d;
        if (!fetch(name, p)) return;
        if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) v = static_cast<int>(p.as_int());
        else if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) v = static_cast<int>(p.as_double());
    }
    void param_impl(const std::string &name, double &v, const double &d) {
        rclcpp::Parameter p; v = d;
        if (!fetch(name, p)) return;
        if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) v = p.as_double();
        else if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) v = static_cast<double>(p.as_int());
    }
    void param_impl(const std::string &name, std::string &v, const std::string &d) {
        rclcpp::Parameter p; v = d;
        if (fetch(name, p) && p.get_type() == rclcpp::ParameterType::PARAMETER_STRING) v = p.as_string();
    }
    void param_impl(const std::string &name, std::vector<double> &v, const std::vector<double> &d) {
        rclcpp::Parameter p; v = d;
        if (!fetch(name, p)) return;
        if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY) v = p.as_double_array();
        else if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER_ARRAY) {
            v.clear(); for (auto x : p.as_integer_array()) v.push_back(static_cast<double>(x));
        }
    }
    template <class T> bool getParam(const std::string &name, T &v) { T d{}; param_impl(name, v, d); return true; }
    void shutdown() { rclcpp::shutdown(); }
};
}  // namespace ros

namespace tf {
using Quaternion = tf2::Quaternion;
using Matrix3x3 = tf2::Matrix3x3;
inline tf2::Quaternion createQuaternionFromRPY(double r, double p, double y) {
    tf2::Quaternion q; q.setRPY(r, p, y); return q;
}
inline geometry_msgs::msg::Quaternion createQuaternionMsgFromRollPitchYaw(double r, double p, double y) {
    tf2::Quaternion q; q.setRPY(r, p, y);
    geometry_msgs::msg::Quaternion m; m.x = q.x(); m.y = q.y(); m.z = q.z(); m.w = q.w();
    return m;
}
}

namespace rosbag {
namespace bagmode { constexpr int Write = 0; }
struct Bag {
    void open(const std::string &, int) {}
    void close() {}
    template <class... A> void write(A &&...) {}
};
}

// ROS1 의 ros.h 가 전역 주입하던 boost placeholders (gravity_factor.h 의 _1)
using namespace boost::placeholders;

#ifndef ROS_INFO
#define ROS_INFO(...)  do { printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define ROS_WARN(...)  do { printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define ROS_ERROR(...) do { fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define ROS_INFO_STREAM(x)  do { std::cout << x << std::endl; } while (0)
#define ROS_ERROR_STREAM(x) do { std::cerr << x << std::endl; } while (0)
#endif
